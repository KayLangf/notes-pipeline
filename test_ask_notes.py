#!/usr/bin/env python3
"""
test_ask_notes.py — unit + integration tests for ask_notes.py.

stdlib unittest + unittest.mock. Chroma runs for real (local, no network);
OpenAI embeddings and the Anthropic messages call are both faked, so this
suite makes zero network calls and needs no API keys of its own.

Run with:
    python3 -m unittest test_ask_notes -v
"""

import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import ask_notes as an
import index_notes as ix


EMBED_DIM = 8


def fake_embedding(text: str):
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return [b / 255.0 for b in digest[:EMBED_DIM]]


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

class FakeCollection:
    """Drives retrieve_chunks() with fully controlled, per-n_results distances."""

    def __init__(self, total: int, responses: dict):
        self._total = total
        self._responses = responses  # n_results -> list[float] distances
        self.query_calls = []

    def count(self):
        return self._total

    def query(self, query_embeddings, n_results, include):
        self.query_calls.append(n_results)
        distances = self._responses[n_results]
        docs = [f"doc{i}" for i in range(len(distances))]
        metas = [{"file_path": f"f{i}.md", "date": "2026-01-01"} for i in range(len(distances))]
        return {"documents": [docs], "metadatas": [metas], "distances": [distances]}


class FakeEmbeddings:
    def __init__(self):
        self.calls = []

    def create(self, model, input):  # noqa: A002
        self.calls.append({"model": model, "input": list(input)})
        data = [SimpleNamespace(embedding=fake_embedding(t)) for t in input]
        return SimpleNamespace(data=data)


class FakeOpenAIClient:
    def __init__(self):
        self.embeddings = FakeEmbeddings()


class FakeMessages:
    def __init__(self, responder):
        self._responder = responder
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self._responder(kwargs)


class FakeAnthropicClient:
    def __init__(self, responder):
        self.messages = FakeMessages(responder)


def text_response(text: str):
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)])


def responder_for(payload: dict):
    return lambda kwargs: text_response(json.dumps(payload))


VALID_ANSWER_PAYLOAD = {
    "answer": "You decided to lock the FHA rate in March.",
    "sources": [{"file_path": "notes/civicreach/2026-03-03-fha-timing.md", "date": "2026-03-03"}],
}


# ---------------------------------------------------------------------------
# _looks_thin
# ---------------------------------------------------------------------------

class LooksThinTests(unittest.TestCase):
    def test_well_separated_is_not_thin(self):
        self.assertFalse(an._looks_thin([0.01, 0.05, 0.1, 0.6]))

    def test_clustered_is_thin(self):
        self.assertTrue(an._looks_thin([0.50, 0.51, 0.52, 0.53]))

    def test_single_distance_is_not_thin(self):
        self.assertFalse(an._looks_thin([0.3]))

    def test_empty_is_not_thin(self):
        self.assertFalse(an._looks_thin([]))

    def test_all_zero_distances_does_not_divide_by_zero(self):
        self.assertFalse(an._looks_thin([0.0, 0.0, 0.0]))

    def test_boundary_ratio_respected(self):
        # spread = (10 - 9) / 10 = 0.1, under the 0.15 default -> thin
        self.assertTrue(an._looks_thin([9.0, 9.3, 9.6, 10.0], spread_ratio=0.15))
        # spread = (10 - 5) / 10 = 0.5, well over 0.15 -> not thin
        self.assertFalse(an._looks_thin([5.0, 7.0, 8.5, 10.0], spread_ratio=0.15))


# ---------------------------------------------------------------------------
# retrieve_chunks (widening behavior, via FakeCollection)
# ---------------------------------------------------------------------------

class RetrieveChunksTests(unittest.TestCase):
    def test_empty_collection_returns_empty_without_querying(self):
        coll = FakeCollection(total=0, responses={})
        result = an.retrieve_chunks(coll, [0.0] * EMBED_DIM)
        self.assertEqual(result, [])
        self.assertEqual(coll.query_calls, [])

    def test_no_widen_when_distances_well_separated(self):
        coll = FakeCollection(total=50, responses={8: [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]})
        result = an.retrieve_chunks(coll, [0.0] * EMBED_DIM)
        self.assertEqual(len(result), 8)
        self.assertEqual(coll.query_calls, [8])

    def test_widens_when_distances_are_flat(self):
        coll = FakeCollection(
            total=50,
            responses={
                8: [0.50, 0.51, 0.52, 0.53, 0.54, 0.55, 0.56, 0.57],
                20: [0.1 * i for i in range(1, 21)],
            },
        )
        result = an.retrieve_chunks(coll, [0.0] * EMBED_DIM)
        self.assertEqual(coll.query_calls, [8, 20])
        self.assertEqual(len(result), 20)

    def test_no_second_call_when_widened_k_not_larger_than_k(self):
        # total == initial_k, so wider_k caps at the same value -> nothing to gain
        coll = FakeCollection(total=8, responses={8: [0.50] * 8})
        an.retrieve_chunks(coll, [0.0] * EMBED_DIM)
        self.assertEqual(coll.query_calls, [8])

    def test_small_collection_uses_total_as_k(self):
        coll = FakeCollection(total=3, responses={3: [0.1, 0.2, 0.9]})
        result = an.retrieve_chunks(coll, [0.0] * EMBED_DIM)
        self.assertEqual(coll.query_calls, [3])
        self.assertEqual(len(result), 3)

    def test_result_shape(self):
        coll = FakeCollection(total=50, responses={8: [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]})
        result = an.retrieve_chunks(coll, [0.0] * EMBED_DIM)
        self.assertEqual(result[0]["document"], "doc0")
        self.assertEqual(result[0]["metadata"]["file_path"], "f0.md")
        self.assertEqual(result[0]["distance"], 0.01)


# ---------------------------------------------------------------------------
# embed_query
# ---------------------------------------------------------------------------

class EmbedQueryTests(unittest.TestCase):
    def test_embeds_single_question_with_index_notes_model(self):
        client = FakeOpenAIClient()
        vector = an.embed_query(client, "what did I decide about the FHA loan?")
        self.assertEqual(len(client.embeddings.calls), 1)
        self.assertEqual(client.embeddings.calls[0]["model"], ix.EMBED_MODEL)
        self.assertEqual(client.embeddings.calls[0]["input"], ["what did I decide about the FHA loan?"])
        self.assertEqual(vector, fake_embedding("what did I decide about the FHA loan?"))


# ---------------------------------------------------------------------------
# build_context_block / ask_claude
# ---------------------------------------------------------------------------

class BuildContextBlockTests(unittest.TestCase):
    def test_includes_labels_and_documents(self):
        chunks = [
            {
                "document": "Decided to lock the FHA rate in March.",
                "metadata": {"file_path": "notes/civicreach/a.md", "date": "2026-03-03", "project": "civicreach", "type": "decision"},
            },
            {
                "document": "Second excerpt text.",
                "metadata": {"file_path": "notes/civicreach/b.md", "date": "2026-03-04", "project": "civicreach", "type": "meeting"},
            },
        ]
        block = an.build_context_block(chunks)
        self.assertIn("[1] file_path: notes/civicreach/a.md", block)
        self.assertIn("date: 2026-03-03", block)
        self.assertIn("Decided to lock the FHA rate in March.", block)
        self.assertIn("[2] file_path: notes/civicreach/b.md", block)
        self.assertIn("---", block)


class AskClaudeTests(unittest.TestCase):
    def test_parses_valid_response(self):
        client = FakeAnthropicClient(responder_for(VALID_ANSWER_PAYLOAD))
        answer, sources = an.ask_claude(client, "question?", [
            {"document": "text", "metadata": {"file_path": "a.md", "date": "2026-03-03"}}
        ])
        self.assertEqual(answer, VALID_ANSWER_PAYLOAD["answer"])
        self.assertEqual(sources, VALID_ANSWER_PAYLOAD["sources"])
        self.assertEqual(client.messages.calls[0]["model"], an.ANSWER_MODEL)

    def test_strips_code_fences(self):
        fenced = "```json\n" + json.dumps(VALID_ANSWER_PAYLOAD) + "\n```"
        client = FakeAnthropicClient(lambda kwargs: text_response(fenced))
        answer, sources = an.ask_claude(client, "question?", [])
        self.assertEqual(answer, VALID_ANSWER_PAYLOAD["answer"])

    def test_empty_answer_raises(self):
        client = FakeAnthropicClient(responder_for({"answer": "   ", "sources": []}))
        with self.assertRaises(ValueError):
            an.ask_claude(client, "question?", [])

    def test_malformed_json_raises(self):
        client = FakeAnthropicClient(lambda kwargs: text_response("not json"))
        with self.assertRaises(json.JSONDecodeError):
            an.ask_claude(client, "question?", [])

    def test_non_dict_sources_entries_filtered_out(self):
        payload = {"answer": "some answer", "sources": [{"file_path": "a.md", "date": "2026-01-01"}, "garbage"]}
        client = FakeAnthropicClient(responder_for(payload))
        _, sources = an.ask_claude(client, "question?", [])
        self.assertEqual(sources, [{"file_path": "a.md", "date": "2026-01-01"}])

    def test_no_chunks_placeholder_is_sent_to_model(self):
        client = FakeAnthropicClient(responder_for(VALID_ANSWER_PAYLOAD))
        an.ask_claude(client, "question?", [])
        sent_content = client.messages.calls[0]["messages"][0]["content"]
        self.assertIn("(no chunks were retrieved)", sent_content)


# ---------------------------------------------------------------------------
# print_result
# ---------------------------------------------------------------------------

class PrintResultTests(unittest.TestCase):
    def test_prints_sources_list(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            an.print_result("The answer.", [{"file_path": "a.md", "date": "2026-03-03"}])
        out = buf.getvalue()
        self.assertIn("The answer.", out)
        self.assertIn("Sources:", out)
        self.assertIn("- a.md (2026-03-03)", out)

    def test_prints_none_when_no_sources(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            an.print_result("I don't know.", [])
        out = buf.getvalue()
        self.assertIn("(none)", out)


# ---------------------------------------------------------------------------
# main() — full CLI wiring against a real local Chroma collection
# ---------------------------------------------------------------------------

class MainCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="ask_notes_test_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.chroma_path = self.tmp / ".chroma"

        for attr, value in (("VAULT", self.tmp), ("CHROMA_PATH", self.chroma_path)):
            patcher = patch.object(ix, attr, value)
            patcher.start()
            self.addCleanup(patcher.stop)

        env_patcher = patch.dict(os.environ, {"OPENAI_API_KEY": "test-key", "ANTHROPIC_API_KEY": "test-key"})
        env_patcher.start()
        self.addCleanup(env_patcher.stop)

    def populate_collection(self):
        client = ix.chromadb.PersistentClient(path=str(self.chroma_path))
        collection = client.get_or_create_collection(ix.COLLECTION_NAME)
        collection.upsert(
            ids=["notes/civicreach/2026-03-03-fha-timing.md::0"],
            embeddings=[fake_embedding("FHA loan timing decision text")],
            documents=["Decided to lock the FHA rate in March, after comparing three lenders."],
            metadatas=[
                {
                    "file_path": "notes/civicreach/2026-03-03-fha-timing.md",
                    "date": "2026-03-03",
                    "type": "decision",
                    "project": "civicreach",
                    "chunk_index": 0,
                    "chunk_count": 1,
                }
            ],
        )
        return collection

    def _run_main(self, question, openai_client=None, anthropic_client=None):
        openai_client = openai_client or FakeOpenAIClient()
        anthropic_client = anthropic_client or FakeAnthropicClient(responder_for(VALID_ANSWER_PAYLOAD))
        with patch.object(an.openai, "OpenAI", return_value=openai_client), \
             patch.object(an.anthropic, "Anthropic", return_value=anthropic_client), \
             patch.object(sys, "argv", ["ask_notes.py", question]):
            buf = io.StringIO()
            with redirect_stdout(buf):
                an.main()
            return buf.getvalue(), openai_client, anthropic_client

    def test_missing_openai_key_exits(self):
        del os.environ["OPENAI_API_KEY"]
        with patch.object(sys, "argv", ["ask_notes.py", "a question"]):
            with self.assertRaises(SystemExit):
                an.main()

    def test_missing_anthropic_key_exits(self):
        del os.environ["ANTHROPIC_API_KEY"]
        with patch.object(sys, "argv", ["ask_notes.py", "a question"]):
            with self.assertRaises(SystemExit):
                an.main()

    def test_no_index_at_all_exits(self):
        with self.assertRaises(SystemExit):
            self._run_main("a question")

    def test_empty_collection_prints_message_without_calling_apis(self):
        client = ix.chromadb.PersistentClient(path=str(self.chroma_path))
        client.get_or_create_collection(ix.COLLECTION_NAME)  # exists, but empty

        out, openai_client, anthropic_client = self._run_main("a question")

        self.assertIn("No notes have been indexed yet", out)
        self.assertEqual(openai_client.embeddings.calls, [])
        self.assertEqual(anthropic_client.messages.calls, [])

    def test_end_to_end_prints_answer_and_sources(self):
        self.populate_collection()

        out, openai_client, anthropic_client = self._run_main("what did I decide about the FHA loan timing?")

        self.assertIn("You decided to lock the FHA rate in March.", out)
        self.assertIn("Sources:", out)
        self.assertIn("notes/civicreach/2026-03-03-fha-timing.md (2026-03-03)", out)
        self.assertEqual(len(openai_client.embeddings.calls), 1)
        self.assertEqual(len(anthropic_client.messages.calls), 1)

    def test_claude_failure_exits_cleanly(self):
        self.populate_collection()
        bad_client = FakeAnthropicClient(lambda kwargs: text_response("not json"))
        with self.assertRaises(SystemExit) as ctx:
            self._run_main("a question", anthropic_client=bad_client)
        self.assertIn("Failed to get an answer", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
