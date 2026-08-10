#!/usr/bin/env python3
"""
test_menubar_app.py — unit tests for the pure logic in menubar_app.py.

menubar_app.py is deliberately split into plain functions (testable here)
and a thin rumps.App wiring layer (on_ask, _ask_worker, _run_worker, ...).
That wiring layer is NOT exercised here on purpose: rumps.Window(...).run()
blocks on a real modal dialog with no one to click it, and rumps.notification
/ rumps.alert / `open` fire real, visible OS side effects (notification
banners, Finder windows) that shouldn't pop up as a side effect of running a
test suite. One safe smoke test instantiates the App (menu construction
only, never .run()) to prove it wires up without crashing.

Run with:
    python3 -m unittest test_menubar_app -v
"""

import os
import shutil
import subprocess
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import menubar_app as ma
import filing_agent as fa
import index_notes as ix


# ---------------------------------------------------------------------------
# load_env_file
# ---------------------------------------------------------------------------

class LoadEnvFileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.env_path = self.tmp / "fake.env"
        self._saved = dict(os.environ)
        self.addCleanup(lambda: (os.environ.clear(), os.environ.update(self._saved)))

    def test_missing_file_is_a_noop(self):
        os.environ.pop("SOME_TEST_VAR", None)
        ma.load_env_file(self.tmp / "does-not-exist.env")
        self.assertNotIn("SOME_TEST_VAR", os.environ)

    def test_parses_export_and_plain_lines(self):
        self.env_path.write_text(
            "# a comment\n\nexport FOO_KEY=bar\nBAZ_KEY=qux\n", encoding="utf-8"
        )
        for key in ("FOO_KEY", "BAZ_KEY"):
            os.environ.pop(key, None)
        ma.load_env_file(self.env_path)
        self.assertEqual(os.environ["FOO_KEY"], "bar")
        self.assertEqual(os.environ["BAZ_KEY"], "qux")

    def test_strips_quotes(self):
        self.env_path.write_text('export QUOTED_KEY="hello world"\n', encoding="utf-8")
        os.environ.pop("QUOTED_KEY", None)
        ma.load_env_file(self.env_path)
        self.assertEqual(os.environ["QUOTED_KEY"], "hello world")

    def test_does_not_override_existing_env(self):
        os.environ["PRESET_KEY"] = "already-set"
        self.env_path.write_text("export PRESET_KEY=from-file\n", encoding="utf-8")
        ma.load_env_file(self.env_path)
        self.assertEqual(os.environ["PRESET_KEY"], "already-set")

    def test_ignores_malformed_lines(self):
        self.env_path.write_text("this line has no equals sign\nexport OK_KEY=1\n", encoding="utf-8")
        os.environ.pop("OK_KEY", None)
        ma.load_env_file(self.env_path)  # must not raise
        self.assertEqual(os.environ["OK_KEY"], "1")


# ---------------------------------------------------------------------------
# run_wrapper_script / tail_lines / format_run_result
# ---------------------------------------------------------------------------

class RunWrapperScriptTests(unittest.TestCase):
    def test_invokes_script_in_script_dir_with_cwd_and_timeout(self):
        with patch.object(ma.subprocess, "run") as mock_run:
            mock_run.return_value = subprocess.CompletedProcess(args=[], returncode=0)
            ma.run_wrapper_script("run_filing_agent.sh", timeout=42)
            args, kwargs = mock_run.call_args
            self.assertEqual(args[0], [str(ma.SCRIPT_DIR / "run_filing_agent.sh")])
            self.assertEqual(kwargs["cwd"], str(ma.SCRIPT_DIR))
            self.assertEqual(kwargs["timeout"], 42)
            self.assertTrue(kwargs["capture_output"])
            self.assertTrue(kwargs["text"])


class TailLinesTests(unittest.TestCase):
    def test_empty_text_returns_placeholder(self):
        self.assertEqual(ma.tail_lines(""), "(no output)")
        self.assertEqual(ma.tail_lines(None), "(no output)")

    def test_fewer_than_n_lines_returns_all(self):
        self.assertEqual(ma.tail_lines("a\nb", n=5), "a\nb")

    def test_returns_last_n_lines_and_skips_blanks(self):
        text = "\n".join([f"line{i}" for i in range(10)] + ["", "  "])
        self.assertEqual(ma.tail_lines(text, n=3), "line7\nline8\nline9")


class FormatRunResultTests(unittest.TestCase):
    def test_success_uses_stdout(self):
        result = subprocess.CompletedProcess(args=[], returncode=0, stdout="added: a.md\nadded: b.md", stderr="")
        title, message = ma.format_run_result("Filing agent", result)
        self.assertEqual(title, "Filing agent finished")
        self.assertIn("added: b.md", message)

    def test_failure_uses_stderr(self):
        result = subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr="Traceback: boom")
        title, message = ma.format_run_result("Indexer", result)
        self.assertEqual(title, "Indexer failed (exit 1)")
        self.assertIn("boom", message)

    def test_failure_falls_back_to_stdout_when_stderr_empty(self):
        result = subprocess.CompletedProcess(args=[], returncode=1, stdout="last log line before crash", stderr="")
        _, message = ma.format_run_result("Indexer", result)
        self.assertIn("last log line before crash", message)


# ---------------------------------------------------------------------------
# build_status_lines
# ---------------------------------------------------------------------------

class BuildStatusLinesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

        self.inbox_dir = self.tmp / "inbox"
        self.inbox_dir.mkdir()
        self.chroma_path = self.tmp / ".chroma"
        self.manifest_path = self.chroma_path / "index_manifest.json"
        self.logs_dir = self.tmp / "logs"

        for attr, value in (("INBOX_DIR", self.inbox_dir),):
            patcher = patch.object(fa, attr, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        for attr, value in (("CHROMA_PATH", self.chroma_path), ("MANIFEST_PATH", self.manifest_path)):
            patcher = patch.object(ix, attr, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        logs_patcher = patch.object(ma, "LOGS_DIR", self.logs_dir)
        logs_patcher.start()
        self.addCleanup(logs_patcher.stop)

    def test_counts_pending_inbox_files_by_extension(self):
        (self.inbox_dir / "a.md").write_text("x")
        (self.inbox_dir / "b.txt").write_text("x")
        (self.inbox_dir / "ignore.pdf").write_text("x")
        lines = ma.build_status_lines(fa, ix)
        self.assertIn("Inbox pending: 2", lines)

    def test_missing_inbox_dir_reported_gracefully(self):
        shutil.rmtree(self.inbox_dir)
        lines = ma.build_status_lines(fa, ix)
        self.assertIn("Inbox pending: (inbox folder not found)", lines)

    def test_reports_manifest_count(self):
        self.chroma_path.mkdir(parents=True)
        self.manifest_path.write_text('{"notes/a.md": {"hash": "x"}, "notes/b.md": {"hash": "y"}}', encoding="utf-8")
        lines = ma.build_status_lines(fa, ix)
        self.assertIn("Notes indexed: 2", lines)

    def test_reports_no_index_when_collection_missing(self):
        lines = ma.build_status_lines(fa, ix)
        self.assertIn("Chunks in Chroma: not indexed yet", lines)

    def test_reports_chunk_count_when_indexed(self):
        client = ix.chromadb.PersistentClient(path=str(self.chroma_path))
        collection = client.get_or_create_collection(ix.COLLECTION_NAME)
        collection.upsert(ids=["a::0"], embeddings=[[0.1, 0.2]], documents=["hi"])
        lines = ma.build_status_lines(fa, ix)
        self.assertIn("Chunks in Chroma: 1", lines)

    def test_reports_never_when_no_log_file(self):
        lines = ma.build_status_lines(fa, ix)
        self.assertIn("Filing agent last ran: never", lines)
        self.assertIn("Indexer last ran: never", lines)

    def test_reports_log_mtime_when_present(self):
        self.logs_dir.mkdir()
        log_path = self.logs_dir / "filing_agent.log"
        log_path.write_text("[2026-08-10 12:00:00] filed something", encoding="utf-8")
        lines = ma.build_status_lines(fa, ix)
        expected_prefix = f"Filing agent last ran: {datetime.fromtimestamp(log_path.stat().st_mtime).strftime('%Y-%m-%d')}"
        self.assertTrue(any(l.startswith(expected_prefix) for l in lines))


# ---------------------------------------------------------------------------
# answer_question / format_answer_for_file / answer_preview
# ---------------------------------------------------------------------------

class FakeCollection:
    def __init__(self, count):
        self._count = count

    def count(self):
        return self._count


class FakeChromaClient:
    def __init__(self, collection=None, raise_on_get=False):
        self._collection = collection
        self._raise = raise_on_get

    def get_collection(self, name):
        if self._raise:
            raise RuntimeError("no such collection")
        return self._collection


def fake_an_module(answer="the answer", sources=None):
    return SimpleNamespace(
        embed_query=Mock(return_value=[0.1, 0.2]),
        retrieve_chunks=Mock(return_value=[{"document": "chunk text", "metadata": {}}]),
        ask_claude=Mock(return_value=(answer, sources if sources is not None else [])),
    )


class AnswerQuestionTests(unittest.TestCase):
    def test_no_collection_raises_helpful_error(self):
        chroma_client = FakeChromaClient(raise_on_get=True)
        an_mod = fake_an_module()
        with self.assertRaises(RuntimeError) as ctx:
            ma.answer_question(object(), object(), chroma_client, an_mod, SimpleNamespace(COLLECTION_NAME="notes"), "q")
        self.assertIn("run the indexer first", str(ctx.exception))

    def test_empty_collection_raises_helpful_error(self):
        chroma_client = FakeChromaClient(collection=FakeCollection(0))
        an_mod = fake_an_module()
        with self.assertRaises(RuntimeError) as ctx:
            ma.answer_question(object(), object(), chroma_client, an_mod, SimpleNamespace(COLLECTION_NAME="notes"), "q")
        self.assertIn("No notes have been indexed", str(ctx.exception))

    def test_happy_path_delegates_to_ask_notes_functions(self):
        chroma_client = FakeChromaClient(collection=FakeCollection(5))
        an_mod = fake_an_module(answer="You decided to lock the rate.", sources=[{"file_path": "a.md", "date": "2026-01-01"}])
        openai_client, anthropic_client = object(), object()

        answer, sources = ma.answer_question(
            openai_client, anthropic_client, chroma_client, an_mod, SimpleNamespace(COLLECTION_NAME="notes"), "what did I decide?"
        )

        self.assertEqual(answer, "You decided to lock the rate.")
        self.assertEqual(sources, [{"file_path": "a.md", "date": "2026-01-01"}])
        an_mod.embed_query.assert_called_once_with(openai_client, "what did I decide?")
        an_mod.retrieve_chunks.assert_called_once()
        an_mod.ask_claude.assert_called_once_with(anthropic_client, "what did I decide?", an_mod.retrieve_chunks.return_value)


class FormatAnswerForFileTests(unittest.TestCase):
    def test_includes_question_answer_and_sources(self):
        text = ma.format_answer_for_file("q?", "the answer", [{"file_path": "a.md", "date": "2026-01-01"}])
        self.assertIn("Q: q?", text)
        self.assertIn("the answer", text)
        self.assertIn("- a.md (2026-01-01)", text)

    def test_no_sources_shows_none(self):
        text = ma.format_answer_for_file("q?", "the answer", [])
        self.assertIn("(none)", text)


class AnswerPreviewTests(unittest.TestCase):
    def test_short_answer_unchanged(self):
        self.assertEqual(ma.answer_preview("short answer"), "short answer")

    def test_long_answer_truncated_with_ellipsis(self):
        long_answer = "word " * 100
        preview = ma.answer_preview(long_answer, limit=50)
        self.assertLessEqual(len(preview), 50)
        self.assertTrue(preview.endswith("…"))


# ---------------------------------------------------------------------------
# App construction (menu wiring only — never calls .run())
# ---------------------------------------------------------------------------

class AppConstructionTests(unittest.TestCase):
    def test_builds_expected_menu(self):
        app = ma.NotesPipelineApp()
        labels = [str(k) for k in app.menu.keys()]
        for expected in (
            "Ask a question…",
            "Run Filing Agent Now",
            "Run Indexer Now",
            "Status…",
            "Open Logs Folder",
        ):
            self.assertIn(expected, labels)
        self.assertEqual(app.title, "📓")

    def test_busy_flags_start_false(self):
        app = ma.NotesPipelineApp()
        self.assertEqual(app._busy, {"ask": False, "filing": False, "index": False})


if __name__ == "__main__":
    unittest.main()
