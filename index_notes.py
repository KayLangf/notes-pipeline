#!/usr/bin/env python3
"""
index_notes.py — embeds and indexes the notes vault into ChromaDB.

Walks NOTES_VAULT/notes/**/*.md (the output of filing_agent.py), chunks each
note's body (~500 tokens/chunk, splitting on headings first and paragraphs
second), embeds the chunks with the OpenAI embeddings API, and upserts them
into a persistent Chroma collection called "notes". Unchanged files (by a
sha256 of their raw contents) are skipped on subsequent runs.

Note: I couldn't locate the Mylo project to match its exact embedding model
choice, so this uses OpenAI's current general-purpose embedding model,
text-embedding-3-small (1536 dims). Swap EMBED_MODEL below if Mylo used
something else (e.g. text-embedding-3-large or the older ada-002).

Usage:
    python3 index_notes.py [--full-reindex]

Env vars:
    NOTES_VAULT      Path to the vault root. Defaults to the iCloud path below.
    OPENAI_API_KEY   Required.
"""

import argparse
import hashlib
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

try:
    import yaml
except ImportError:
    sys.exit("Missing dependency: pyyaml. Install with:\n    pip3 install pyyaml")

try:
    import chromadb
except ImportError:
    sys.exit("Missing dependency: chromadb. Install with:\n    pip3 install chromadb")

try:
    import openai
except ImportError:
    sys.exit("Missing dependency: openai. Install with:\n    pip3 install openai")

try:
    import tiktoken
except ImportError:
    sys.exit("Missing dependency: tiktoken. Install with:\n    pip3 install tiktoken")


DEFAULT_VAULT = os.path.expanduser(
    "~/Library/Mobile Documents/com~apple~CloudDocs/Notes"
)
VAULT = Path(os.environ.get("NOTES_VAULT", DEFAULT_VAULT))

NOTES_DIR = VAULT / "notes"
CHROMA_PATH = VAULT / ".chroma"
MANIFEST_PATH = CHROMA_PATH / "index_manifest.json"

COLLECTION_NAME = "notes"
EMBED_MODEL = "text-embedding-3-small"  # see module docstring
CHUNK_TARGET_TOKENS = 500
EMBED_BATCH_SIZE = 96  # chunks per OpenAI embeddings.create call


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# Manifest (tracks per-file content hash -> lets us skip unchanged files)
# ---------------------------------------------------------------------------

def load_manifest() -> dict:
    if not MANIFEST_PATH.exists():
        return {}
    try:
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        log(f"WARNING: could not read manifest at {MANIFEST_PATH}, starting fresh")
        return {}


def save_manifest(manifest: dict) -> None:
    CHROMA_PATH.mkdir(parents=True, exist_ok=True)
    tmp_path = MANIFEST_PATH.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    tmp_path.replace(MANIFEST_PATH)


# ---------------------------------------------------------------------------
# Frontmatter parsing (matches the "---\nYAML\n---\n\nbody" shape filing_agent.py writes)
# ---------------------------------------------------------------------------

def parse_frontmatter(text: str) -> Tuple[dict, str]:
    if not text.startswith("---"):
        return {}, text
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, text
    _, fm_block, body = parts
    meta = yaml.safe_load(fm_block)
    if not isinstance(meta, dict):
        meta = {}
    return meta, body.lstrip("\n")


# ---------------------------------------------------------------------------
# Chunking: headings first, then paragraphs, then a hard token split as a
# last resort for a single paragraph that's still too big on its own.
# ---------------------------------------------------------------------------

_HEADING_RE = re.compile(r"^#{1,6}\s")


def split_into_sections(body: str) -> List[str]:
    """Split on markdown ATX headings; each section keeps its heading line."""
    sections, current = [], []
    for line in body.splitlines():
        if _HEADING_RE.match(line) and current:
            sections.append("\n".join(current).strip("\n"))
            current = [line]
        else:
            current.append(line)
    if current:
        sections.append("\n".join(current).strip("\n"))
    sections = [s for s in sections if s.strip()]
    return sections or ([body] if body.strip() else [])


def split_into_paragraphs(section: str) -> List[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", section) if p.strip()]


def hard_split_by_tokens(text: str, enc, target_tokens: int) -> List[str]:
    """Last resort: a single paragraph that alone exceeds target_tokens."""
    tokens = enc.encode(text)
    return [
        enc.decode(tokens[i : i + target_tokens])
        for i in range(0, len(tokens), target_tokens)
    ]


def pack_paragraphs(paragraphs: List[str], enc, target_tokens: int) -> List[str]:
    chunks: List[str] = []
    current: List[str] = []
    current_tokens = 0

    for para in paragraphs:
        para_tokens = len(enc.encode(para))

        if para_tokens > target_tokens:
            if current:
                chunks.append("\n\n".join(current))
                current, current_tokens = [], 0
            chunks.extend(hard_split_by_tokens(para, enc, target_tokens))
            continue

        if current and current_tokens + para_tokens > target_tokens:
            chunks.append("\n\n".join(current))
            current, current_tokens = [], 0

        current.append(para)
        current_tokens += para_tokens

    if current:
        chunks.append("\n\n".join(current))
    return chunks


def chunk_body(body: str, enc, target_tokens: int = CHUNK_TARGET_TOKENS) -> List[str]:
    chunks: List[str] = []
    for section in split_into_sections(body):
        if len(enc.encode(section)) <= target_tokens:
            chunks.append(section.strip())
        else:
            chunks.extend(
                c.strip() for c in pack_paragraphs(split_into_paragraphs(section), enc, target_tokens)
            )
    return [c for c in chunks if c]


# ---------------------------------------------------------------------------
# Embedding + indexing
# ---------------------------------------------------------------------------

def embed_all(client, texts: List[str]) -> List[List[float]]:
    vectors: List[List[float]] = []
    for i in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[i : i + EMBED_BATCH_SIZE]
        response = client.embeddings.create(model=EMBED_MODEL, input=batch)
        vectors.extend(item.embedding for item in response.data)
    return vectors


def process_file(openai_client, collection, path: Path, raw_bytes: bytes, enc) -> dict:
    """Chunk, embed, and upsert one file. Returns a result dict; raises on error."""
    text = raw_bytes.decode("utf-8")
    meta, body = parse_frontmatter(text)
    body = body.strip()
    if not body:
        raise ValueError("note has no body content after frontmatter")

    chunks = chunk_body(body, enc)
    if not chunks:
        raise ValueError("chunking produced no chunks")

    rel_path = str(path.relative_to(VAULT))
    tags = [str(t) for t in (meta.get("tags") or [])]

    embeddings = embed_all(openai_client, chunks)

    ids = [f"{rel_path}::{i}" for i in range(len(chunks))]
    metadatas = []
    for i in range(len(chunks)):
        metadata = {
            "file_path": rel_path,
            "date": str(meta.get("date") or ""),
            "type": str(meta.get("type") or ""),
            "project": str(meta.get("project") or ""),
            "chunk_index": i,
            "chunk_count": len(chunks),
        }
        if tags:  # Chroma rejects an empty list as a metadata value
            metadata["tags"] = tags
        metadatas.append(metadata)

    # Upsert the new chunks first (no window where the file has zero chunks
    # indexed), then delete any stale trailing chunks left over from a
    # previous, longer version of this file.
    collection.upsert(ids=ids, embeddings=embeddings, metadatas=metadatas, documents=chunks)
    collection.delete(
        where={"$and": [{"file_path": rel_path}, {"chunk_index": {"$gte": len(chunks)}}]}
    )

    return {"rel_path": rel_path, "chunk_count": len(chunks)}


def main():
    parser = argparse.ArgumentParser(description="Embed and index the notes vault into ChromaDB.")
    parser.add_argument(
        "--full-reindex",
        action="store_true",
        help="Re-embed every file regardless of content hash.",
    )
    args = parser.parse_args()

    if not NOTES_DIR.is_dir():
        sys.exit(f"Notes directory not found: {NOTES_DIR}")

    manifest = load_manifest()
    files = sorted(NOTES_DIR.rglob("*.md"))

    if not files and not manifest:
        # Truly nothing to do — don't even touch the Chroma store or require
        # an OpenAI client for a no-op run.
        log(f"No .md files found under {NOTES_DIR} and no existing index. Nothing to do.")
        return

    if files and not os.environ.get("OPENAI_API_KEY"):
        log(
            "WARNING: OPENAI_API_KEY is not set in the environment. "
            "This will fail unless credentials are resolved another way."
        )

    # A files-empty-but-manifest-nonempty run (every note got deleted since
    # the last pass) still needs Chroma, to purge those stale chunks — but
    # doesn't need an embeddings client since nothing will be embedded.
    openai_client = openai.OpenAI() if files else None
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    collection = chroma_client.get_or_create_collection(COLLECTION_NAME)
    enc = tiktoken.encoding_for_model(EMBED_MODEL) if files else None

    mode = "FULL REINDEX" if args.full_reindex else "INCREMENTAL"
    log(f"Starting index run [{mode}] — {len(files)} file(s) under {NOTES_DIR}")

    fresh_manifest: dict = {}
    added = updated = skipped = errored = 0
    chunks_written = 0
    error_list = []
    seen_rel_paths = set()

    for path in files:
        rel_path = str(path.relative_to(VAULT))
        seen_rel_paths.add(rel_path)

        try:
            raw_bytes = path.read_bytes()
        except OSError as e:
            errored += 1
            error_list.append((rel_path, str(e)))
            log(f"  ERROR reading {rel_path}: {e}")
            continue

        content_hash = sha256_bytes(raw_bytes)
        prior = manifest.get(rel_path)

        if not args.full_reindex and prior and prior.get("hash") == content_hash:
            fresh_manifest[rel_path] = prior
            skipped += 1
            log(f"  skip (unchanged): {rel_path}")
            continue

        try:
            result = process_file(openai_client, collection, path, raw_bytes, enc)
        except Exception as e:  # noqa: BLE001 - one bad file must not kill the batch
            errored += 1
            error_list.append((rel_path, str(e)))
            log(f"  ERROR: {rel_path} — {e}")
            continue

        fresh_manifest[rel_path] = {
            "hash": content_hash,
            "chunk_count": result["chunk_count"],
            "indexed_at": datetime.now().isoformat(timespec="seconds"),
        }
        chunks_written += result["chunk_count"]
        if prior is None:
            added += 1
            log(f"  added: {rel_path} ({result['chunk_count']} chunks)")
        else:
            updated += 1
            log(f"  updated: {rel_path} ({result['chunk_count']} chunks)")

    # Purge chunks for files that used to exist but are gone from the vault now.
    removed = 0
    for rel_path in sorted(set(manifest) - seen_rel_paths):
        collection.delete(where={"file_path": rel_path})
        removed += 1
        log(f"  removed (source deleted): {rel_path}")

    save_manifest(fresh_manifest)

    log("--- Summary ---")
    log(f"Files scanned: {len(files)}")
    log(f"Added: {added}  Updated: {updated}  Skipped (unchanged): {skipped}  Errors: {errored}")
    log(f"Chunks written this run: {chunks_written}")
    if removed:
        log(f"Removed (source file deleted): {removed}")
    if error_list:
        log(f"Errors: {len(error_list)}")
        for rel_path, msg in error_list:
            log(f"  {rel_path}: {msg}")
    else:
        log("Errors: 0")


if __name__ == "__main__":
    main()
