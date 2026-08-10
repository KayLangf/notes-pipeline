#!/usr/bin/env python3
"""
filing_agent.py — Phase 3 of the notes pipeline.

Scans NOTES_VAULT/inbox/ for raw .md/.txt notes, sends each to Claude for
cleanup + classification, and files the result into NOTES_VAULT/notes/<project>/
with YAML frontmatter. Originals are archived, never deleted.

Usage:
    python3 filing_agent.py [--dry-run]

Env vars:
    NOTES_VAULT        Path to the vault root. Defaults to the iCloud path below.
    ANTHROPIC_API_KEY   Required (unless resolved via `ant auth login`).
"""

import argparse
import json
import os
import re
import shutil
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Optional

try:
    import yaml
except ImportError:
    sys.exit(
        "Missing dependency: pyyaml. Install with:\n"
        "    pip3 install pyyaml"
    )

try:
    import anthropic
except ImportError:
    sys.exit(
        "Missing dependency: anthropic. Install with:\n"
        "    pip3 install anthropic"
    )


DEFAULT_VAULT = os.path.expanduser(
    "~/Library/Mobile Documents/com~apple~CloudDocs/Notes"
)
VAULT = Path(os.environ.get("NOTES_VAULT", DEFAULT_VAULT))

INBOX_DIR = VAULT / "inbox"
NOTES_DIR = VAULT / "notes"
ARCHIVE_DIR = VAULT / "archive" / "inbox-processed"

MODEL = "claude-sonnet-4-6"

ALLOWED_TYPES = {"meeting", "braindump", "idea", "research", "decision"}
ALLOWED_PROJECTS = {
    "civicreach",
    "radiovelo",
    "permitiq",
    "infusionpoints",
    "novel",
    "personal",
}
FALLBACK_PROJECT = "personal"

SUPPORTED_EXTENSIONS = {".md", ".txt"}

SYSTEM_PROMPT = f"""You are a note-filing assistant. You will be given the raw contents of a \
personal note (possibly messy: fragments, typos, shorthand, meeting scribbles).

Your job:
1. Clean up formatting — fix typos, break into paragraphs or bullets where it \
improves readability. Do NOT editorialize, summarize away detail, or add content \
that isn't in the original note.
2. Infer:
   - type: one of {sorted(ALLOWED_TYPES)}
   - project: one of {sorted(ALLOWED_PROJECTS)} — infer from content, don't guess \
wildly; use "personal" as the fallback when the project isn't clearly one of the \
named ones.
   - tags: 2 to 5 short, relevant lowercase tags
   - title_slug: a short kebab-case slug (2-6 words, no dates) summarizing the note
   - date_mentioned: if the note explicitly mentions a specific date it is about \
(e.g. "meeting on March 3rd", "2026-01-15 standup"), return it as YYYY-MM-DD. \
Otherwise return null.

Respond with ONLY strict JSON, no markdown code fences, no commentary, matching \
exactly this shape:
{{
  "type": "...",
  "project": "...",
  "tags": ["...", "..."],
  "title_slug": "...",
  "date_mentioned": "YYYY-MM-DD or null",
  "cleaned_body": "..."
}}"""


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}")


def slugify(text: str, fallback: str = "note") -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9]+", "-", text)
    text = re.sub(r"-{2,}", "-", text).strip("-")
    text = "-".join(text.split("-")[:8])  # cap length
    return text or fallback


def parse_date_mentioned(value) -> Optional[date]:
    if not value or not isinstance(value, str):
        return None
    try:
        return datetime.strptime(value.strip(), "%Y-%m-%d").date()
    except ValueError:
        return None


def call_claude(client: "anthropic.Anthropic", raw_text: str) -> dict:
    response = client.messages.create(
        model=MODEL,
        max_tokens=4096,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": raw_text}],
    )
    text_blocks = [b.text for b in response.content if b.type == "text"]
    raw_json = "".join(text_blocks).strip()

    # Tolerate accidental code-fence wrapping despite instructions.
    if raw_json.startswith("```"):
        raw_json = re.sub(r"^```(?:json)?\s*", "", raw_json)
        raw_json = re.sub(r"\s*```$", "", raw_json)

    data = json.loads(raw_json)  # raises on malformed JSON — caught by caller

    required = {"type", "project", "tags", "title_slug", "cleaned_body"}
    missing = required - data.keys()
    if missing:
        raise ValueError(f"model response missing fields: {sorted(missing)}")

    return data


def validate_and_normalize(data: dict) -> dict:
    note_type = data.get("type")
    if note_type not in ALLOWED_TYPES:
        note_type = "braindump"

    project = data.get("project")
    if project not in ALLOWED_PROJECTS:
        project = FALLBACK_PROJECT

    tags = data.get("tags") or []
    tags = [str(t).strip().lower() for t in tags if str(t).strip()]
    tags = tags[:5] if len(tags) > 5 else tags
    if not tags:
        tags = [project]

    slug = slugify(str(data.get("title_slug") or ""))

    cleaned_body = str(data.get("cleaned_body") or "").strip()
    if not cleaned_body:
        raise ValueError("model returned empty cleaned_body")

    return {
        "type": note_type,
        "project": project,
        "tags": tags,
        "title_slug": slug,
        "date_mentioned": parse_date_mentioned(data.get("date_mentioned")),
        "cleaned_body": cleaned_body,
    }


def unique_target_path(project_dir: Path, base_name: str) -> Path:
    candidate = project_dir / f"{base_name}.md"
    if not candidate.exists():
        return candidate
    n = 2
    while True:
        candidate = project_dir / f"{base_name}-{n}.md"
        if not candidate.exists():
            return candidate
        n += 1


def unique_archive_path(archive_dir: Path, filename: str) -> Path:
    candidate = archive_dir / filename
    if not candidate.exists():
        return candidate
    stem, ext = os.path.splitext(filename)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    return archive_dir / f"{stem}-{ts}{ext}"


def build_note_file(frontmatter: dict, body: str) -> str:
    fm_yaml = yaml.safe_dump(
        frontmatter, default_flow_style=False, sort_keys=False, allow_unicode=True
    )
    return f"---\n{fm_yaml}---\n\n{body}\n"


def process_file(client, src_path: Path, dry_run: bool) -> dict:
    """Returns a result dict; raises on unrecoverable per-file error."""
    raw_text = src_path.read_text(encoding="utf-8")
    if not raw_text.strip():
        raise ValueError("file is empty")

    raw = call_claude(client, raw_text)
    norm = validate_and_normalize(raw)

    note_date = norm["date_mentioned"] or date.today()
    date_str = note_date.isoformat()

    frontmatter = {
        "date": date_str,
        "type": norm["type"],
        "project": norm["project"],
        "tags": norm["tags"],
        "source": f"inbox/{src_path.name}",
    }

    project_dir = NOTES_DIR / norm["project"]
    base_name = f"{date_str}-{norm['title_slug']}"

    if dry_run:
        target = project_dir / f"{base_name}.md"  # best-effort preview path
        return {
            "status": "would-file",
            "target": str(target),
            "project": norm["project"],
            "type": norm["type"],
        }

    project_dir.mkdir(parents=True, exist_ok=True)
    target = unique_target_path(project_dir, base_name)
    target.write_text(build_note_file(frontmatter, norm["cleaned_body"]), encoding="utf-8")

    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    archive_target = unique_archive_path(ARCHIVE_DIR, src_path.name)
    shutil.move(str(src_path), str(archive_target))

    return {
        "status": "filed",
        "target": str(target),
        "archived": str(archive_target),
        "project": norm["project"],
        "type": norm["type"],
    }


def main():
    parser = argparse.ArgumentParser(description="File raw inbox notes into the vault.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would happen without writing or moving any files.",
    )
    args = parser.parse_args()

    if not INBOX_DIR.is_dir():
        sys.exit(f"Inbox directory not found: {INBOX_DIR}")

    if not os.environ.get("ANTHROPIC_API_KEY"):
        log(
            "WARNING: ANTHROPIC_API_KEY is not set in the environment. "
            "This will fail unless credentials are resolved another way "
            "(e.g. `ant auth login`)."
        )

    client = anthropic.Anthropic()

    files = sorted(
        p for p in INBOX_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not files:
        log(f"No .md/.txt files found in {INBOX_DIR}. Nothing to do.")
        return

    mode = "DRY RUN" if args.dry_run else "LIVE"
    log(f"Starting filing run [{mode}] — {len(files)} file(s) in inbox")

    results = []
    errors = []

    for path in files:
        try:
            result = process_file(client, path, args.dry_run)
            results.append((path.name, result))
            if args.dry_run:
                log(f"  would file: {path.name} -> {result['target']}")
            else:
                log(f"  filed: {path.name} -> {result['target']}")
        except Exception as e:  # noqa: BLE001 - one bad file must not kill the batch
            errors.append((path.name, str(e)))
            log(f"  ERROR: {path.name} left in inbox — {e}")

    log("--- Summary ---")
    log(f"Processed: {len(results)} / {len(files)}")
    for name, result in results:
        verb = "would land" if args.dry_run else "landed"
        log(f"  {name} {verb} at {result['target']} (project={result['project']}, type={result['type']})")
    if errors:
        log(f"Errors: {len(errors)} (left in inbox for retry)")
        for name, msg in errors:
            log(f"  {name}: {msg}")
    else:
        log("Errors: 0")


if __name__ == "__main__":
    main()
