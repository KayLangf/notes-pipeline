#!/usr/bin/env python3
"""
ask_notes.py — ask a question against the notes vault via RAG.

Embeds the question with the same OpenAI embedding model index_notes.py used
(imported from there directly, so the two can't drift apart), retrieves the
most relevant chunks from the "notes" Chroma collection, and asks Claude to
answer using only those chunks, citing which note(s) it drew from.

Note: I couldn't locate the Mylo project to copy its exact top_k reasoning
(see the same caveat in index_notes.py), so the "widen if thin" logic below
is my own heuristic — see _looks_thin()'s docstring for how it decides.

Usage:
    python3 ask_notes.py "what did I decide about the FHA loan timing?"

To run as a standalone `ask` command from anywhere:
    chmod +x ask_notes.py
    ln -s "$(pwd)/ask_notes.py" /usr/local/bin/ask   # or anywhere else on your PATH
    ask "what did I decide about the FHA loan timing?"

Env vars:
    NOTES_VAULT         Path to the vault root (same var filing_agent.py / index_notes.py use).
    OPENAI_API_KEY      Required (embeds the question).
    ANTHROPIC_API_KEY   Required (answers the question).
"""

import argparse
import json
import os
import re
import sys
from typing import List, Tuple

try:
    import openai
except ImportError:
    sys.exit("Missing dependency: openai. Install with:\n    pip3 install openai")

try:
    import anthropic
except ImportError:
    sys.exit("Missing dependency: anthropic. Install with:\n    pip3 install anthropic")

# Sibling module — reused so the embedding model and vault/collection
# constants can never drift out of sync with what index_notes.py actually
# indexed. Works fine even when this file is invoked via a PATH symlink:
# Python resolves the symlink and adds the real script's directory to
# sys.path before this import runs.
import index_notes as ix

ANSWER_MODEL = "claude-sonnet-4-6"

INITIAL_TOP_K = 8
WIDENED_TOP_K = 20
# How "flat" the top-k distance curve has to be before we treat the results
# as thin and widen the net. (worst - best) / worst below this ratio means
# no retrieved chunk stood out as meaningfully closer than the rest — a sign
# the narrow top_k missed better matches sitting just outside it.
THIN_SPREAD_RATIO = 0.15

MAX_ANSWER_TOKENS = 1024

SYSTEM_PROMPT = """You are a research assistant answering questions about the user's personal notes vault.

You will be given a user question and a set of retrieved note excerpts, each labeled with an index, its \
source file path, and date.

Rules:
1. Answer ONLY using information in the provided excerpts. Do not use outside knowledge, and do not guess \
or extrapolate beyond what is explicitly stated.
2. If the excerpts don't contain enough information to answer the question, say so plainly in "answer" — \
do not fabricate a response. In that case "sources" must be an empty list.
3. Every note you draw on to build the answer must be listed in "sources", using its exact file_path and \
date as given in the excerpt labels. Do not list a note in "sources" unless you actually used it.

Respond with ONLY strict JSON, no markdown code fences, no commentary, matching exactly this shape:
{
  "answer": "...",
  "sources": [{"file_path": "...", "date": "..."}, ...]
}"""


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

def embed_query(client, question: str) -> List[float]:
    response = client.embeddings.create(model=ix.EMBED_MODEL, input=[question])
    return response.data[0].embedding


def _looks_thin(distances: List[float], spread_ratio: float = THIN_SPREAD_RATIO) -> bool:
    """True when the top-k distances are clustered together — no chunk stands
    out as clearly more relevant than the rest, suggesting the initial top_k
    net was too narrow and widening it may surface better matches."""
    if len(distances) < 2:
        return False
    best, worst = distances[0], distances[-1]
    if worst == 0:
        return False
    return (worst - best) / worst < spread_ratio


def retrieve_chunks(
    collection, query_embedding: List[float], initial_k: int = INITIAL_TOP_K, widened_k: int = WIDENED_TOP_K
) -> List[dict]:
    total = collection.count()
    if total == 0:
        return []

    k = min(initial_k, total)
    results = collection.query(
        query_embeddings=[query_embedding], n_results=k, include=["documents", "metadatas", "distances"]
    )
    distances = results["distances"][0]

    wider_k = min(widened_k, total)
    if _looks_thin(distances) and wider_k > k:
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=wider_k,
            include=["documents", "metadatas", "distances"],
        )

    return [
        {"document": doc, "metadata": meta, "distance": dist}
        for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0])
    ]


# ---------------------------------------------------------------------------
# Prompting Claude
# ---------------------------------------------------------------------------

def build_context_block(chunks: List[dict]) -> str:
    parts = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk["metadata"]
        label = (
            f"[{i}] file_path: {meta.get('file_path', 'unknown')} | date: {meta.get('date', 'unknown')} "
            f"| project: {meta.get('project', 'unknown')} | type: {meta.get('type', 'unknown')}"
        )
        parts.append(f"{label}\n{chunk['document']}")
    return "\n\n---\n\n".join(parts)


def ask_claude(client, question: str, chunks: List[dict]) -> Tuple[str, List[dict]]:
    context_block = build_context_block(chunks) if chunks else "(no chunks were retrieved)"
    user_content = f"Question: {question}\n\nRetrieved note excerpts:\n\n{context_block}"

    response = client.messages.create(
        model=ANSWER_MODEL,
        max_tokens=MAX_ANSWER_TOKENS,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_content}],
    )
    text_blocks = [b.text for b in response.content if b.type == "text"]
    raw_json = "".join(text_blocks).strip()

    if raw_json.startswith("```"):
        raw_json = re.sub(r"^```(?:json)?\s*", "", raw_json)
        raw_json = re.sub(r"\s*```$", "", raw_json)

    data = json.loads(raw_json)  # raises on malformed JSON — caller's problem to surface

    answer = str(data.get("answer") or "").strip()
    if not answer:
        raise ValueError("model response missing an 'answer'")

    sources = data.get("sources") or []
    sources = [s for s in sources if isinstance(s, dict)]

    return answer, sources


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def print_result(answer: str, sources: List[dict]) -> None:
    print(answer)
    print()
    print("Sources:")
    if sources:
        for s in sources:
            print(f"  - {s.get('file_path', 'unknown')} ({s.get('date', 'unknown')})")
    else:
        print("  (none)")


def main():
    parser = argparse.ArgumentParser(description="Ask a question against your notes vault via RAG.")
    parser.add_argument("question", help="The question to ask.")
    args = parser.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set — required to embed the question.")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set — required to answer the question.")

    chroma_client = ix.chromadb.PersistentClient(path=str(ix.CHROMA_PATH))
    try:
        collection = chroma_client.get_collection(ix.COLLECTION_NAME)
    except Exception:
        sys.exit(f"No notes index found at {ix.CHROMA_PATH} — run index_notes.py first.")

    if collection.count() == 0:
        print("No notes have been indexed yet. Run index_notes.py first.")
        return

    openai_client = openai.OpenAI()
    anthropic_client = anthropic.Anthropic()

    query_embedding = embed_query(openai_client, args.question)
    chunks = retrieve_chunks(collection, query_embedding)

    try:
        answer, sources = ask_claude(anthropic_client, args.question, chunks)
    except Exception as e:
        sys.exit(f"Failed to get an answer: {e}")

    print_result(answer, sources)


if __name__ == "__main__":
    main()
