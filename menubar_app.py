#!/usr/bin/env python3
"""
menubar_app.py — a macOS menu bar frontend for the notes pipeline.

Sits in the menu bar and gives you:
  - Ask a question…       RAG query against the indexed vault (reuses ask_notes.py)
  - Run Filing Agent Now  triggers run_filing_agent.sh on demand
  - Run Indexer Now       triggers run_index_notes.sh on demand
  - Status…               inbox backlog, indexed note/chunk counts, last run times
  - Open Logs Folder      reveals ~/notes-pipeline/logs in Finder

"Run Now" goes through the same wrapper scripts the launchd jobs use (not a
reimplementation), so a manual click behaves identically to a scheduled run —
same env loading, same log file, same behavior.

Usage:
    python3 menubar_app.py

Dependencies beyond the rest of the pipeline: rumps (and its own pyobjc-core /
pyobjc-framework-Cocoa deps). If `pip3 install rumps` tries to compile
pyobjc-core from source and fails, download the prebuilt wheel instead:
    pip3 download --no-deps -d /tmp/pyobjc pyobjc-core
    pip3 install --user /tmp/pyobjc/pyobjc_core-*.whl
    pip3 download --no-deps -d /tmp/pyobjc "pyobjc-framework-Cocoa==<same version>"
    pip3 install --user /tmp/pyobjc/pyobjc_framework_cocoa-*.whl
    pip3 install --user rumps

Env vars:
    NOTES_VAULT         Path to the vault root (same var the other scripts use).
    OPENAI_API_KEY      Required to ask questions.
    ANTHROPIC_API_KEY   Required to ask questions.
Both keys are also loaded from ~/.notes-pipeline.env at startup if present
(see .env.example), independent of how this app was launched.
"""

import os
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
LOGS_DIR = SCRIPT_DIR / "logs"
ENV_FILE = Path.home() / ".notes-pipeline.env"
RUN_TIMEOUT_SECONDS = 1800


# ---------------------------------------------------------------------------
# Pure logic — kept free of rumps/AppKit so it can be unit tested without a
# live GUI event loop. The rumps.App class below is a thin wiring layer over
# these functions.
# ---------------------------------------------------------------------------

def load_env_file(path: Path = ENV_FILE) -> None:
    """Populate os.environ from a simple `export KEY=VALUE` / `KEY=VALUE`
    file, without overriding anything already set in the real environment."""
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def run_wrapper_script(script_name: str, timeout: int = RUN_TIMEOUT_SECONDS) -> subprocess.CompletedProcess:
    """Run one of the launchd wrapper scripts — the same code path the
    scheduled launchd jobs use — and capture its output."""
    script_path = SCRIPT_DIR / script_name
    return subprocess.run(
        [str(script_path)], capture_output=True, text=True, timeout=timeout, cwd=str(SCRIPT_DIR)
    )


def tail_lines(text: str, n: int = 5) -> str:
    lines = [line for line in (text or "").strip().splitlines() if line.strip()]
    return "\n".join(lines[-n:]) if lines else "(no output)"


def format_run_result(label: str, result: subprocess.CompletedProcess) -> Tuple[str, str]:
    """(title, message) for a notification describing a finished on-demand run."""
    ok = result.returncode == 0
    title = f"{label} finished" if ok else f"{label} failed (exit {result.returncode})"
    message = tail_lines(result.stdout) if ok else tail_lines(result.stderr or result.stdout)
    return title, message


def build_status_lines(fa_module, ix_module) -> List[str]:
    """Status summary. Takes the filing_agent/index_notes modules as params
    so tests can pass in ones with monkeypatched paths."""
    lines = []

    try:
        if fa_module.INBOX_DIR.is_dir():
            pending = [
                p for p in fa_module.INBOX_DIR.iterdir()
                if p.is_file() and p.suffix.lower() in fa_module.SUPPORTED_EXTENSIONS
            ]
            lines.append(f"Inbox pending: {len(pending)}")
        else:
            lines.append("Inbox pending: (inbox folder not found)")
    except OSError as e:
        lines.append(f"Inbox pending: error ({e})")

    try:
        manifest = ix_module.load_manifest()
        lines.append(f"Notes indexed: {len(manifest)}")
    except OSError as e:
        lines.append(f"Notes indexed: error ({e})")

    try:
        chroma_client = ix_module.chromadb.PersistentClient(path=str(ix_module.CHROMA_PATH))
        collection = chroma_client.get_collection(ix_module.COLLECTION_NAME)
        lines.append(f"Chunks in Chroma: {collection.count()}")
    except Exception:
        lines.append("Chunks in Chroma: not indexed yet")

    for label, log_name in (("Filing agent", "filing_agent.log"), ("Indexer", "index_notes.log")):
        log_path = LOGS_DIR / log_name
        if log_path.exists():
            mtime = datetime.fromtimestamp(log_path.stat().st_mtime)
            lines.append(f"{label} last ran: {mtime.strftime('%Y-%m-%d %H:%M:%S')}")
        else:
            lines.append(f"{label} last ran: never")

    return lines


def answer_question(openai_client, anthropic_client, chroma_client, an_module, ix_module, question: str):
    """Core RAG call — reuses ask_notes.py's own tested functions rather than
    reimplementing retrieval/prompting here."""
    try:
        collection = chroma_client.get_collection(ix_module.COLLECTION_NAME)
    except Exception as e:
        raise RuntimeError("No notes index found — run the indexer first.") from e

    if collection.count() == 0:
        raise RuntimeError("No notes have been indexed yet.")

    embedding = an_module.embed_query(openai_client, question)
    chunks = an_module.retrieve_chunks(collection, embedding)
    return an_module.ask_claude(anthropic_client, question, chunks)


def format_answer_for_file(question: str, answer: str, sources: list) -> str:
    if sources:
        source_lines = "\n".join(
            f"- {s.get('file_path', 'unknown')} ({s.get('date', 'unknown')})" for s in sources
        )
    else:
        source_lines = "  (none)"
    return f"Q: {question}\n\n{answer}\n\nSources:\n{source_lines}\n"


def answer_preview(answer: str, limit: int = 200) -> str:
    answer = answer.strip()
    return answer if len(answer) <= limit else answer[: limit - 1].rstrip() + "…"


# ---------------------------------------------------------------------------
# GUI wiring
# ---------------------------------------------------------------------------

load_env_file()  # before anything constructs an OpenAI/Anthropic client

try:
    import rumps
except ImportError:
    sys.exit(
        "Missing dependency: rumps. See the module docstring for the pyobjc "
        "wheel workaround if `pip3 install rumps` fails to compile."
    )

try:
    import openai
except ImportError:
    sys.exit("Missing dependency: openai. Install with:\n    pip3 install openai")

try:
    import anthropic
except ImportError:
    sys.exit("Missing dependency: anthropic. Install with:\n    pip3 install anthropic")

import filing_agent as fa
import index_notes as ix
import ask_notes as an


class NotesPipelineApp(rumps.App):
    def __init__(self):
        super().__init__("NotesPipeline", title="📓", quit_button="Quit")
        self.menu = [
            "Ask a question…",
            None,
            "Run Filing Agent Now",
            "Run Indexer Now",
            None,
            "Status…",
            "Open Logs Folder",
        ]
        self._busy = {"ask": False, "filing": False, "index": False}

    # ---- Ask ----

    @rumps.clicked("Ask a question…")
    def on_ask(self, _sender):
        if self._busy["ask"]:
            rumps.notification("Notes Pipeline", "Still working", "Please wait for the current question to finish.")
            return

        response = rumps.Window(
            message="What do you want to know?",
            title="Ask Notes",
            default_text="",
            ok="Ask",
            cancel="Cancel",
        ).run()
        if not response.clicked:
            return
        question = response.text.strip()
        if not question:
            return

        self._busy["ask"] = True
        threading.Thread(target=self._ask_worker, args=(question,), daemon=True).start()

    def _ask_worker(self, question: str) -> None:
        try:
            chroma_client = ix.chromadb.PersistentClient(path=str(ix.CHROMA_PATH))
            openai_client = openai.OpenAI()
            anthropic_client = anthropic.Anthropic()
            answer, sources = answer_question(openai_client, anthropic_client, chroma_client, an, ix, question)

            LOGS_DIR.mkdir(parents=True, exist_ok=True)
            out_path = LOGS_DIR / "last_answer.txt"
            out_path.write_text(format_answer_for_file(question, answer, sources), encoding="utf-8")
            subprocess.run(["open", str(out_path)])

            rumps.notification(
                title="Answer ready",
                subtitle=question if len(question) <= 60 else question[:59] + "…",
                message=answer_preview(answer),
            )
        except Exception as e:  # noqa: BLE001 - surface any failure as a notification, never crash the app
            rumps.notification(title="Ask failed", subtitle="", message=str(e))
        finally:
            self._busy["ask"] = False

    # ---- Run now ----

    @rumps.clicked("Run Filing Agent Now")
    def on_run_filing(self, _sender):
        self._trigger_run("filing", "run_filing_agent.sh", "Filing agent")

    @rumps.clicked("Run Indexer Now")
    def on_run_index(self, _sender):
        self._trigger_run("index", "run_index_notes.sh", "Indexer")

    def _trigger_run(self, key: str, script_name: str, label: str) -> None:
        if self._busy[key]:
            rumps.notification("Notes Pipeline", "Still running", f"{label} is already running.")
            return
        self._busy[key] = True
        threading.Thread(target=self._run_worker, args=(key, script_name, label), daemon=True).start()

    def _run_worker(self, key: str, script_name: str, label: str) -> None:
        try:
            result = run_wrapper_script(script_name)
            title, message = format_run_result(label, result)
            rumps.notification(title=title, subtitle="", message=message)
        except subprocess.TimeoutExpired:
            rumps.notification(
                title=f"{label} timed out",
                subtitle="",
                message=f"Still running after {RUN_TIMEOUT_SECONDS}s — check logs.",
            )
        except Exception as e:  # noqa: BLE001
            rumps.notification(title=f"{label} failed", subtitle="", message=str(e))
        finally:
            self._busy[key] = False

    # ---- Status / logs ----

    @rumps.clicked("Status…")
    def on_status(self, _sender):
        lines = build_status_lines(fa, ix)
        rumps.alert(title="Notes Pipeline Status", message="\n".join(lines))

    @rumps.clicked("Open Logs Folder")
    def on_open_logs(self, _sender):
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        subprocess.run(["open", str(LOGS_DIR)])


def main():
    NotesPipelineApp().run()


if __name__ == "__main__":
    main()
