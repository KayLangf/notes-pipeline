#!/usr/bin/env python3
"""
test_filing_agent.py — unit + integration tests for filing_agent.py.

Pure stdlib (unittest + unittest.mock) — no pytest/network required.
No real Anthropic API calls are made; anthropic.Anthropic is always mocked.

Run with:
    python3 -m unittest test_filing_agent -v
"""

import json
import os
import shutil
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import yaml

import filing_agent as fa


# ---------------------------------------------------------------------------
# Fakes for the Anthropic client — no network calls anywhere in this suite.
# ---------------------------------------------------------------------------

def _text_response(text: str):
    """Build an object shaped like an anthropic Message with one text block."""
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)])


class FakeMessages:
    def __init__(self, responder):
        self._responder = responder
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self._responder(kwargs)


class FakeClient:
    """responder(kwargs) -> a fake Message (see _text_response)."""

    def __init__(self, responder):
        self.messages = FakeMessages(responder)


def responder_for(payload: dict):
    """A responder that always returns the same JSON payload."""
    return lambda kwargs: _text_response(json.dumps(payload))


VALID_PAYLOAD = {
    "type": "meeting",
    "project": "civicreach",
    "tags": ["outreach", "planning"],
    "title_slug": "civicreach-outreach-plan",
    "date_mentioned": None,
    "cleaned_body": "## Meeting Notes\n\n- Discussed outreach plan for CivicReach.",
}


# ---------------------------------------------------------------------------
# Pure function unit tests
# ---------------------------------------------------------------------------

class SlugifyTests(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(fa.slugify("Hello, World!!"), "hello-world")

    def test_collapses_and_strips_hyphens(self):
        self.assertEqual(fa.slugify("--Weird___Punct***"), "weird-punct")

    def test_caps_at_eight_words(self):
        text = " ".join(f"word{i}" for i in range(20))
        slug = fa.slugify(text)
        self.assertEqual(len(slug.split("-")), 8)

    def test_empty_uses_fallback(self):
        self.assertEqual(fa.slugify(""), "note")
        self.assertEqual(fa.slugify("   ", fallback="custom"), "custom")

    def test_punctuation_only_uses_fallback(self):
        self.assertEqual(fa.slugify("!!!???"), "note")


class ParseDateMentionedTests(unittest.TestCase):
    def test_valid_date(self):
        self.assertEqual(fa.parse_date_mentioned("2026-01-15"), date(2026, 1, 15))

    def test_valid_date_with_whitespace(self):
        self.assertEqual(fa.parse_date_mentioned("  2026-01-15  "), date(2026, 1, 15))

    def test_none_returns_none(self):
        self.assertIsNone(fa.parse_date_mentioned(None))

    def test_non_string_returns_none(self):
        self.assertIsNone(fa.parse_date_mentioned(20260115))

    def test_garbage_string_returns_none(self):
        self.assertIsNone(fa.parse_date_mentioned("not-a-date"))

    def test_wrong_format_returns_none(self):
        self.assertIsNone(fa.parse_date_mentioned("01/15/2026"))


class ValidateAndNormalizeTests(unittest.TestCase):
    def test_passthrough_valid_data(self):
        norm = fa.validate_and_normalize(dict(VALID_PAYLOAD))
        self.assertEqual(norm["type"], "meeting")
        self.assertEqual(norm["project"], "civicreach")
        self.assertEqual(norm["tags"], ["outreach", "planning"])
        self.assertEqual(norm["title_slug"], "civicreach-outreach-plan")
        self.assertIsNone(norm["date_mentioned"])

    def test_all_spec_projects_accepted(self):
        # civicreach | radiovelo | permitiq | infusionpoints | novel | personal
        for project in ("civicreach", "radiovelo", "permitiq", "infusionpoints", "novel", "personal"):
            data = dict(VALID_PAYLOAD, project=project)
            norm = fa.validate_and_normalize(data)
            self.assertEqual(norm["project"], project)

    def test_invalid_type_falls_back_to_braindump(self):
        data = dict(VALID_PAYLOAD, type="not-a-real-type")
        norm = fa.validate_and_normalize(data)
        self.assertEqual(norm["type"], "braindump")

    def test_invalid_project_falls_back_to_personal(self):
        data = dict(VALID_PAYLOAD, project="not-a-real-project")
        norm = fa.validate_and_normalize(data)
        self.assertEqual(norm["project"], "personal")

    def test_tags_are_lowercased_and_stripped(self):
        data = dict(VALID_PAYLOAD, tags=[" Outreach ", "PLANNING"])
        norm = fa.validate_and_normalize(data)
        self.assertEqual(norm["tags"], ["outreach", "planning"])

    def test_tags_capped_at_five(self):
        data = dict(VALID_PAYLOAD, tags=[f"tag{i}" for i in range(10)])
        norm = fa.validate_and_normalize(data)
        self.assertEqual(len(norm["tags"]), 5)

    def test_empty_tags_fall_back_to_project_name(self):
        data = dict(VALID_PAYLOAD, tags=[])
        norm = fa.validate_and_normalize(data)
        self.assertEqual(norm["tags"], [norm["project"]])

    def test_empty_cleaned_body_raises(self):
        data = dict(VALID_PAYLOAD, cleaned_body="   ")
        with self.assertRaises(ValueError):
            fa.validate_and_normalize(data)

    def test_date_mentioned_parsed_through(self):
        data = dict(VALID_PAYLOAD, date_mentioned="2026-03-03")
        norm = fa.validate_and_normalize(data)
        self.assertEqual(norm["date_mentioned"], date(2026, 3, 3))


class UniquePathTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_target_path_no_collision(self):
        target = fa.unique_target_path(self.tmp, "2026-08-10-my-note")
        self.assertEqual(target, self.tmp / "2026-08-10-my-note.md")

    def test_target_path_increments_on_collision(self):
        (self.tmp / "2026-08-10-my-note.md").write_text("existing")
        target = fa.unique_target_path(self.tmp, "2026-08-10-my-note")
        self.assertEqual(target, self.tmp / "2026-08-10-my-note-2.md")

    def test_target_path_increments_past_multiple_collisions(self):
        (self.tmp / "note.md").write_text("x")
        (self.tmp / "note-2.md").write_text("x")
        target = fa.unique_target_path(self.tmp, "note")
        self.assertEqual(target, self.tmp / "note-3.md")

    def test_archive_path_no_collision(self):
        target = fa.unique_archive_path(self.tmp, "raw.md")
        self.assertEqual(target, self.tmp / "raw.md")

    def test_archive_path_collision_adds_timestamp_suffix(self):
        (self.tmp / "raw.md").write_text("existing")
        target = fa.unique_archive_path(self.tmp, "raw.md")
        self.assertNotEqual(target, self.tmp / "raw.md")
        self.assertTrue(target.name.startswith("raw-"))
        self.assertTrue(target.name.endswith(".md"))


class BuildNoteFileTests(unittest.TestCase):
    def test_frontmatter_and_body_shape(self):
        frontmatter = {
            "date": "2026-08-10",
            "type": "meeting",
            "project": "civicreach",
            "tags": ["a", "b"],
            "source": "inbox/raw.md",
        }
        out = fa.build_note_file(frontmatter, "Body text here.")
        self.assertTrue(out.startswith("---\n"))
        self.assertIn("---\n\nBody text here.\n", out)

        fm_block = out.split("---\n")[1]
        parsed = yaml.safe_load(fm_block)
        self.assertEqual(parsed, frontmatter)
        self.assertIsInstance(parsed["date"], str)  # must round-trip as str, not a YAML date


class CallClaudeTests(unittest.TestCase):
    def test_parses_clean_json(self):
        client = FakeClient(responder_for(VALID_PAYLOAD))
        data = fa.call_claude(client, "raw note text")
        self.assertEqual(data, VALID_PAYLOAD)
        # sanity: raw text was actually sent to the model
        self.assertEqual(client.messages.calls[0]["messages"][0]["content"], "raw note text")
        self.assertEqual(client.messages.calls[0]["model"], fa.MODEL)

    def test_strips_code_fences(self):
        fenced = "```json\n" + json.dumps(VALID_PAYLOAD) + "\n```"
        client = FakeClient(lambda kwargs: _text_response(fenced))
        data = fa.call_claude(client, "raw note text")
        self.assertEqual(data, VALID_PAYLOAD)

    def test_missing_required_field_raises(self):
        bad_payload = dict(VALID_PAYLOAD)
        del bad_payload["tags"]
        client = FakeClient(responder_for(bad_payload))
        with self.assertRaises(ValueError):
            fa.call_claude(client, "raw note text")

    def test_malformed_json_raises(self):
        client = FakeClient(lambda kwargs: _text_response("not json at all {{{"))
        with self.assertRaises(json.JSONDecodeError):
            fa.call_claude(client, "raw note text")


# ---------------------------------------------------------------------------
# Integration tests: process_file() and main() against a temp vault
# ---------------------------------------------------------------------------

class VaultTestCase(unittest.TestCase):
    """Base class: builds a temp vault and patches filing_agent's module globals."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="filing_agent_test_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

        self.inbox = self.tmp / "inbox"
        self.notes = self.tmp / "notes"
        self.archive = self.tmp / "archive" / "inbox-processed"
        self.inbox.mkdir(parents=True)

        for attr, value in (
            ("VAULT", self.tmp),
            ("INBOX_DIR", self.inbox),
            ("NOTES_DIR", self.notes),
            ("ARCHIVE_DIR", self.archive),
        ):
            patcher = patch.object(fa, attr, value)
            patcher.start()
            self.addCleanup(patcher.stop)

        env_patcher = patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"})
        env_patcher.start()
        self.addCleanup(env_patcher.stop)

    def write_inbox_file(self, name: str, content: str) -> Path:
        path = self.inbox / name
        path.write_text(content, encoding="utf-8")
        return path


class ProcessFileTests(VaultTestCase):
    def test_dry_run_writes_and_moves_nothing(self):
        src = self.write_inbox_file("raw.md", "some messy note about civicreach")
        client = FakeClient(responder_for(VALID_PAYLOAD))

        result = fa.process_file(client, src, dry_run=True)

        self.assertEqual(result["status"], "would-file")
        self.assertTrue(src.exists(), "dry-run must not move the original")
        self.assertFalse(self.notes.exists(), "dry-run must not create the notes dir")
        self.assertFalse(self.archive.exists(), "dry-run must not create the archive dir")

    def test_live_run_files_note_and_archives_original(self):
        src = self.write_inbox_file("raw.md", "some messy note about civicreach")
        client = FakeClient(responder_for(VALID_PAYLOAD))

        result = fa.process_file(client, src, dry_run=False)

        target = Path(result["target"])
        self.assertTrue(target.exists())
        self.assertEqual(target.parent, self.notes / "civicreach")
        self.assertFalse(src.exists(), "original must be moved out of inbox")

        archived = Path(result["archived"])
        self.assertTrue(archived.exists())
        self.assertEqual(archived.read_text(), "some messy note about civicreach")

        text = target.read_text()
        fm_block = text.split("---\n")[1]
        fm = yaml.safe_load(fm_block)
        self.assertEqual(fm["type"], "meeting")
        self.assertEqual(fm["project"], "civicreach")
        self.assertEqual(fm["tags"], ["outreach", "planning"])
        self.assertEqual(fm["source"], "inbox/raw.md")
        self.assertEqual(fm["date"], date.today().isoformat())
        self.assertIn("Discussed outreach plan for CivicReach.", text)

    def test_uses_explicit_date_mentioned_in_note(self):
        src = self.write_inbox_file("raw.md", "standup notes 2026-01-15")
        payload = dict(VALID_PAYLOAD, date_mentioned="2026-01-15")
        client = FakeClient(responder_for(payload))

        result = fa.process_file(client, src, dry_run=False)

        target = Path(result["target"])
        self.assertEqual(target.name, "2026-01-15-civicreach-outreach-plan.md")
        fm = yaml.safe_load(target.read_text().split("---\n")[1])
        self.assertEqual(fm["date"], "2026-01-15")

    def test_empty_file_raises_before_calling_model(self):
        src = self.write_inbox_file("empty.md", "   \n  ")
        client = FakeClient(responder_for(VALID_PAYLOAD))

        with self.assertRaises(ValueError):
            fa.process_file(client, src, dry_run=False)

        self.assertEqual(client.messages.calls, [], "model should never be called for an empty file")
        self.assertTrue(src.exists(), "file must be left in place on error")

    def test_filename_collision_gets_suffixed(self):
        project_dir = self.notes / "civicreach"
        project_dir.mkdir(parents=True)
        existing_name = f"{date.today().isoformat()}-civicreach-outreach-plan.md"
        (project_dir / existing_name).write_text("pre-existing note")

        src = self.write_inbox_file("raw.md", "another note")
        client = FakeClient(responder_for(VALID_PAYLOAD))
        result = fa.process_file(client, src, dry_run=False)

        self.assertTrue(Path(result["target"]).name.endswith("-2.md"))
        # the pre-existing file must survive untouched
        self.assertEqual((project_dir / existing_name).read_text(), "pre-existing note")


class MainBatchTests(VaultTestCase):
    def _run_main(self, args, responder):
        with patch.object(fa.anthropic, "Anthropic", return_value=FakeClient(responder)), \
             patch.object(sys, "argv", ["filing_agent.py", *args]):
            fa.main()

    def test_missing_inbox_dir_exits(self):
        shutil.rmtree(self.inbox)
        with self.assertRaises(SystemExit):
            self._run_main([], responder_for(VALID_PAYLOAD))

    def test_no_files_is_a_noop(self):
        # inbox exists but is empty — must not raise, must not touch notes/archive
        self._run_main([], responder_for(VALID_PAYLOAD))
        self.assertFalse(self.notes.exists())
        self.assertFalse(self.archive.exists())

    def test_ignores_non_note_extensions(self):
        self.write_inbox_file("ignore.pdf", "binary-ish content")
        self.write_inbox_file("good.md", "a real note about civicreach")

        self._run_main([], responder_for(VALID_PAYLOAD))

        self.assertTrue((self.inbox / "ignore.pdf").exists(), "unsupported extensions must be left alone")
        self.assertFalse((self.inbox / "good.md").exists(), "the .md file should have been processed")

    def test_bad_file_does_not_kill_batch(self):
        self.write_inbox_file("good.md", "a real note about civicreach")
        self.write_inbox_file("bad.txt", "TRIGGER_BAD_JSON this note breaks parsing")

        def responder(kwargs):
            content = kwargs["messages"][0]["content"]
            if "TRIGGER_BAD_JSON" in content:
                return _text_response("this is not json")
            return _text_response(json.dumps(VALID_PAYLOAD))

        self._run_main([], responder)

        # good file: filed and archived
        self.assertFalse((self.inbox / "good.md").exists())
        filed = list((self.notes / "civicreach").glob("*.md"))
        self.assertEqual(len(filed), 1)
        archived = list(self.archive.glob("good.md"))
        self.assertEqual(len(archived), 1)

        # bad file: left in inbox, nothing written for it
        self.assertTrue((self.inbox / "bad.txt").exists())

    def test_dry_run_leaves_filesystem_untouched(self):
        self.write_inbox_file("good.md", "a real note about civicreach")

        self._run_main(["--dry-run"], responder_for(VALID_PAYLOAD))

        self.assertTrue((self.inbox / "good.md").exists(), "dry-run must not move files")
        self.assertFalse(self.notes.exists(), "dry-run must not create output files")
        self.assertFalse(self.archive.exists(), "dry-run must not create archive files")


if __name__ == "__main__":
    unittest.main()
