#!/usr/bin/env python3
"""
test_index_notes.py — unit + integration tests for index_notes.py.

stdlib unittest + unittest.mock. Chroma and tiktoken run for real (both are
local, no network); only the OpenAI embeddings call is faked, so this suite
makes zero network calls and needs no OPENAI_API_KEY.

Run with:
    python3 -m unittest test_index_notes -v
"""

import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import yaml

import index_notes as ix


# ---------------------------------------------------------------------------
# Fake OpenAI client — deterministic, dependency-free embeddings.
# ---------------------------------------------------------------------------

EMBED_DIM = 8


def fake_embedding(text: str):
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return [b / 255.0 for b in digest[:EMBED_DIM]]


class FakeEmbeddings:
    def __init__(self):
        self.calls = []  # list of input batches, for batching assertions

    def create(self, model, input):  # noqa: A002 - matches openai's kwarg name
        self.calls.append(list(input))
        data = [SimpleNamespace(embedding=fake_embedding(t)) for t in input]
        return SimpleNamespace(data=data)


class FakeOpenAIClient:
    def __init__(self):
        self.embeddings = FakeEmbeddings()


# ---------------------------------------------------------------------------
# Pure function unit tests
# ---------------------------------------------------------------------------

class Sha256BytesTests(unittest.TestCase):
    def test_deterministic(self):
        self.assertEqual(ix.sha256_bytes(b"hello"), ix.sha256_bytes(b"hello"))

    def test_differs_on_different_input(self):
        self.assertNotEqual(ix.sha256_bytes(b"hello"), ix.sha256_bytes(b"world"))


class ParseFrontmatterTests(unittest.TestCase):
    def test_parses_valid_frontmatter(self):
        text = (
            "---\n"
            "date: '2026-08-10'\n"
            "type: meeting\n"
            "project: civicreach\n"
            "tags:\n- a\n- b\n"
            "---\n\n"
            "Body content here.\n"
        )
        meta, body = ix.parse_frontmatter(text)
        self.assertEqual(meta["type"], "meeting")
        self.assertEqual(meta["project"], "civicreach")
        self.assertEqual(meta["tags"], ["a", "b"])
        self.assertEqual(body.strip(), "Body content here.")

    def test_no_frontmatter_returns_whole_text_as_body(self):
        text = "Just a plain note, no frontmatter at all."
        meta, body = ix.parse_frontmatter(text)
        self.assertEqual(meta, {})
        self.assertEqual(body, text)

    def test_body_can_contain_further_horizontal_rules(self):
        text = "---\ntype: idea\n---\n\nIntro\n\n---\n\nMore after a markdown hr.\n"
        meta, body = ix.parse_frontmatter(text)
        self.assertEqual(meta["type"], "idea")
        self.assertIn("More after a markdown hr.", body)

    def test_malformed_yaml_raises(self):
        text = "---\nbad: [unterminated\n---\n\nBody\n"
        with self.assertRaises(yaml.YAMLError):
            ix.parse_frontmatter(text)


class SectionAndParagraphSplitTests(unittest.TestCase):
    def test_split_into_sections_by_heading(self):
        body = "# Heading One\npara a\n\n## Heading Two\npara b\npara c"
        sections = ix.split_into_sections(body)
        self.assertEqual(len(sections), 2)
        self.assertTrue(sections[0].startswith("# Heading One"))
        self.assertTrue(sections[1].startswith("## Heading Two"))

    def test_no_heading_is_one_section(self):
        body = "just a paragraph\n\nanother paragraph"
        sections = ix.split_into_sections(body)
        self.assertEqual(sections, [body])

    def test_empty_body_yields_no_sections(self):
        self.assertEqual(ix.split_into_sections("   \n  "), [])

    def test_split_into_paragraphs(self):
        section = "para one line a\nline b\n\npara two\n\n\npara three"
        paras = ix.split_into_paragraphs(section)
        self.assertEqual(paras, ["para one line a\nline b", "para two", "para three"])


class ChunkBodyTests(unittest.TestCase):
    def setUp(self):
        self.enc = ix.tiktoken.encoding_for_model(ix.EMBED_MODEL)

    def test_short_body_is_a_single_chunk(self):
        body = "A short braindump note about nothing in particular."
        chunks = ix.chunk_body(body, self.enc)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0], body)

    def test_headings_become_separate_chunks_when_each_is_short(self):
        body = "# One\nshort content\n\n# Two\nshort content\n\n# Three\nshort content"
        chunks = ix.chunk_body(body, self.enc, target_tokens=500)
        self.assertEqual(len(chunks), 3)
        for c in chunks:
            self.assertLessEqual(len(self.enc.encode(c)), 500)

    def test_oversized_section_splits_by_paragraph(self):
        # One heading, but the section is long enough that it must split.
        para = "word " * 40  # ~40 tokens per paragraph
        body = "# Big Section\n\n" + "\n\n".join([para] * 20)  # ~800+ tokens
        chunks = ix.chunk_body(body, self.enc, target_tokens=100)
        self.assertGreater(len(chunks), 1)
        for c in chunks:
            self.assertLessEqual(len(self.enc.encode(c)), 100)

    def test_single_oversized_paragraph_hard_splits(self):
        body = "word " * 500  # a single paragraph, no blank lines, way over target
        chunks = ix.chunk_body(body, self.enc, target_tokens=100)
        self.assertGreater(len(chunks), 1)
        for c in chunks:
            self.assertLessEqual(len(self.enc.encode(c)), 100)
        # content must survive the hard split (decode/re-encode at a token
        # boundary isn't guaranteed to conserve token count exactly once
        # whitespace is stripped, but no words should be lost or duplicated)
        reconstructed_words = sum(len(c.split()) for c in chunks)
        self.assertEqual(reconstructed_words, len(body.split()))

    def test_all_chunks_within_target_across_mixed_body(self):
        para = "sentence content here. " * 15
        body = (
            "# Intro\nshort intro text\n\n"
            "# Details\n\n" + "\n\n".join([para] * 8) + "\n\n"
            "# Wrap Up\nshort closing text"
        )
        chunks = ix.chunk_body(body, self.enc, target_tokens=150)
        self.assertGreater(len(chunks), 3)
        for c in chunks:
            self.assertLessEqual(len(self.enc.encode(c)), 150)


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.chroma_path = self.tmp / ".chroma"
        self.manifest_path = self.chroma_path / "index_manifest.json"
        for attr, value in (("CHROMA_PATH", self.chroma_path), ("MANIFEST_PATH", self.manifest_path)):
            patcher = patch.object(ix, attr, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_missing_manifest_returns_empty(self):
        self.assertEqual(ix.load_manifest(), {})

    def test_round_trip(self):
        data = {"notes/a.md": {"hash": "abc", "chunk_count": 2}}
        ix.save_manifest(data)
        self.assertEqual(ix.load_manifest(), data)

    def test_corrupt_manifest_returns_empty_without_raising(self):
        self.chroma_path.mkdir(parents=True)
        self.manifest_path.write_text("{not valid json", encoding="utf-8")
        self.assertEqual(ix.load_manifest(), {})


# ---------------------------------------------------------------------------
# Integration tests: process_file() / main() against a real (local) Chroma
# instance and a fake OpenAI client.
# ---------------------------------------------------------------------------

class VaultTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="index_notes_test_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

        self.notes_dir = self.tmp / "notes"
        self.chroma_path = self.tmp / ".chroma"
        self.manifest_path = self.chroma_path / "index_manifest.json"
        self.notes_dir.mkdir(parents=True)

        for attr, value in (
            ("VAULT", self.tmp),
            ("NOTES_DIR", self.notes_dir),
            ("CHROMA_PATH", self.chroma_path),
            ("MANIFEST_PATH", self.manifest_path),
        ):
            patcher = patch.object(ix, attr, value)
            patcher.start()
            self.addCleanup(patcher.stop)

        env_patcher = patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"})
        env_patcher.start()
        self.addCleanup(env_patcher.stop)

        self.enc = ix.tiktoken.encoding_for_model(ix.EMBED_MODEL)

    def write_note(self, rel_path: str, frontmatter: dict, body: str) -> Path:
        path = self.notes_dir / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        fm_yaml = yaml.safe_dump(frontmatter, default_flow_style=False, sort_keys=False)
        path.write_text(f"---\n{fm_yaml}---\n\n{body}\n", encoding="utf-8")
        return path

    def make_collection(self):
        client = ix.chromadb.PersistentClient(path=str(self.chroma_path))
        return client.get_or_create_collection(ix.COLLECTION_NAME)


SAMPLE_FRONTMATTER = {
    "date": "2026-08-10",
    "type": "meeting",
    "project": "civicreach",
    "tags": ["outreach", "planning"],
    "source": "inbox/raw.md",
}


class ProcessFileTests(VaultTestCase):
    def test_upserts_chunks_with_expected_metadata(self):
        path = self.write_note(
            "civicreach/2026-08-10-test.md",
            SAMPLE_FRONTMATTER,
            "# Section One\nsome content\n\n# Section Two\nmore content",
        )
        collection = self.make_collection()
        client = FakeOpenAIClient()

        result = ix.process_file(client, collection, path, path.read_bytes(), self.enc)

        self.assertEqual(result["chunk_count"], 2)
        rel_path = "notes/civicreach/2026-08-10-test.md"
        got = collection.get(ids=[f"{rel_path}::0", f"{rel_path}::1"], include=["metadatas", "documents"])
        self.assertEqual(len(got["ids"]), 2)
        meta0 = got["metadatas"][got["ids"].index(f"{rel_path}::0")]
        self.assertEqual(meta0["file_path"], rel_path)
        self.assertEqual(meta0["date"], "2026-08-10")
        self.assertEqual(meta0["type"], "meeting")
        self.assertEqual(meta0["project"], "civicreach")
        self.assertEqual(meta0["tags"], ["outreach", "planning"])
        self.assertEqual(meta0["chunk_index"], 0)
        self.assertEqual(meta0["chunk_count"], 2)

    def test_empty_body_raises(self):
        path = self.write_note("civicreach/empty.md", SAMPLE_FRONTMATTER, "")
        collection = self.make_collection()
        client = FakeOpenAIClient()
        with self.assertRaises(ValueError):
            ix.process_file(client, collection, path, path.read_bytes(), self.enc)

    def test_note_without_frontmatter_still_indexes(self):
        path = self.notes_dir / "civicreach" / "plain.md"
        path.parent.mkdir(parents=True)
        path.write_text("Just body text, no frontmatter.", encoding="utf-8")
        collection = self.make_collection()
        client = FakeOpenAIClient()

        result = ix.process_file(client, collection, path, path.read_bytes(), self.enc)
        self.assertEqual(result["chunk_count"], 1)

    def test_shrinking_file_drops_stale_trailing_chunks(self):
        path = self.write_note(
            "civicreach/shrink.md",
            SAMPLE_FRONTMATTER,
            "# A\ncontent a\n\n# B\ncontent b\n\n# C\ncontent c",
        )
        collection = self.make_collection()
        client = FakeOpenAIClient()
        ix.process_file(client, collection, path, path.read_bytes(), self.enc)

        # rewrite with fewer sections
        path.write_text(
            "---\n" + yaml.safe_dump(SAMPLE_FRONTMATTER, sort_keys=False) + "---\n\n# Only One\njust this",
            encoding="utf-8",
        )
        result = ix.process_file(client, collection, path, path.read_bytes(), self.enc)
        self.assertEqual(result["chunk_count"], 1)

        rel_path = "notes/civicreach/shrink.md"
        remaining = collection.get(where={"file_path": rel_path})
        self.assertEqual(len(remaining["ids"]), 1)
        self.assertEqual(remaining["ids"], [f"{rel_path}::0"])

    def test_embeddings_batched_for_many_chunks(self):
        # force many small sections so we exceed EMBED_BATCH_SIZE (96)
        body = "\n\n".join(f"# H{i}\nshort content {i}" for i in range(120))
        path = self.write_note("civicreach/many.md", SAMPLE_FRONTMATTER, body)
        collection = self.make_collection()
        client = FakeOpenAIClient()

        result = ix.process_file(client, collection, path, path.read_bytes(), self.enc)

        self.assertEqual(result["chunk_count"], 120)
        self.assertEqual(len(client.embeddings.calls), 2)  # 96 + 24
        self.assertEqual(len(client.embeddings.calls[0]), 96)
        self.assertEqual(len(client.embeddings.calls[1]), 24)


class MainIndexRunTests(VaultTestCase):
    def _run_main(self, args, client=None):
        client = client or FakeOpenAIClient()
        with patch.object(ix.openai, "OpenAI", return_value=client), \
             patch.object(sys, "argv", ["index_notes.py", *args]):
            ix.main()
        return client

    def test_missing_notes_dir_exits(self):
        shutil.rmtree(self.notes_dir)
        with self.assertRaises(SystemExit):
            self._run_main([])

    def test_no_files_is_a_noop(self):
        self._run_main([])
        self.assertFalse(self.chroma_path.exists())

    def test_first_run_adds_all_files(self):
        self.write_note("civicreach/a.md", SAMPLE_FRONTMATTER, "# H\nsome content")
        self.write_note("personal/b.md", dict(SAMPLE_FRONTMATTER, project="personal"), "# H\nother content")

        self._run_main([])

        manifest = ix.load_manifest()
        self.assertEqual(set(manifest), {"notes/civicreach/a.md", "notes/personal/b.md"})

        collection = self.make_collection()
        self.assertEqual(collection.count(), 2)

    def test_second_run_skips_unchanged_files(self):
        self.write_note("civicreach/a.md", SAMPLE_FRONTMATTER, "# H\nsome content")
        self._run_main([])
        client = self._run_main([])
        # no embeddings.create calls at all on the second, unchanged run
        self.assertEqual(client.embeddings.calls, [])

    def test_modified_file_gets_reembedded_as_updated(self):
        path = self.write_note("civicreach/a.md", SAMPLE_FRONTMATTER, "# H\noriginal content")
        self._run_main([])

        path.write_text(
            "---\n" + yaml.safe_dump(SAMPLE_FRONTMATTER, sort_keys=False) + "---\n\n# H\nchanged content",
            encoding="utf-8",
        )
        client = self._run_main([])
        self.assertEqual(len(client.embeddings.calls), 1)

        collection = self.make_collection()
        doc = collection.get(ids=["notes/civicreach/a.md::0"], include=["documents"])
        self.assertIn("changed content", doc["documents"][0])

    def test_full_reindex_reembeds_unchanged_files(self):
        self.write_note("civicreach/a.md", SAMPLE_FRONTMATTER, "# H\nsome content")
        self._run_main([])
        client = self._run_main(["--full-reindex"])
        self.assertGreater(len(client.embeddings.calls), 0)

    def test_deleted_file_is_purged_from_collection(self):
        path = self.write_note("civicreach/a.md", SAMPLE_FRONTMATTER, "# H\nsome content")
        self._run_main([])
        path.unlink()

        self._run_main([])

        collection = self.make_collection()
        self.assertEqual(collection.count(), 0)
        self.assertNotIn("notes/civicreach/a.md", ix.load_manifest())

    def test_bad_file_does_not_kill_batch(self):
        self.write_note("civicreach/good.md", SAMPLE_FRONTMATTER, "# H\nreal content")
        bad_path = self.notes_dir / "civicreach" / "bad.md"
        bad_path.write_text("---\nbad: [unterminated\n---\n\nBody\n", encoding="utf-8")

        self._run_main([])

        manifest = ix.load_manifest()
        self.assertIn("notes/civicreach/good.md", manifest)
        self.assertNotIn("notes/civicreach/bad.md", manifest)

        collection = self.make_collection()
        self.assertEqual(collection.count(), 1)


if __name__ == "__main__":
    unittest.main()
