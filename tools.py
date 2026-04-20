"""
tools.py:   tool implementations that the agent can call.

Each tool is a plain Python function. The TOOL_DEFINITIONS list contains
the JSON schemas that get passed to the LLM so it knows when and how to
call each tool. The TOOL_REGISTRY maps tool names → functions.

Tools
-----
search_documents(query, n_results)                          — semantic search over ChromaDB
summarize_document(filename)                                — fetch all chunks for one file
list_documents()                                            — list all ingested filenames
query_csv(filename, filter_column, filter_value, group_by)  — structured CSV aggregation
"""
import csv
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

from config import cfg


# ---------------------------------------------------------------------------
# Lazy singletons — initialised once, reused across tool calls
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _get_collection() -> chromadb.Collection:
    client = chromadb.PersistentClient(
        path=cfg.chroma_persist_dir,
        settings=Settings(anonymized_telemetry=False),
    )
    col = client.get_or_create_collection(
        name=cfg.chroma_collection,
        metadata={"hnsw:space": "cosine", "embedding_model": cfg.embedding_model},
    )
    # Guard: querying with a different embedding model than what was used to
    # ingest produces semantically meaningless results with no obvious error.
    stored = col.metadata.get("embedding_model")
    if stored and stored != cfg.embedding_model:
        raise ValueError(
            f"Collection was built with '{stored}' embeddings but "
            f"EMBEDDING_MODEL is now '{cfg.embedding_model}'. "
            f"Delete '{cfg.chroma_persist_dir}' and re-ingest to reset."
        )
    return col


@lru_cache(maxsize=1)
def _get_embedder() -> SentenceTransformer:
    return SentenceTransformer(cfg.embedding_model)


# ---------------------------------------------------------------------------
# Tool: search_documents
# ---------------------------------------------------------------------------

def search_documents(query: str, n_results: int | None = None) -> str:
    """
    Semantic search over all ingested documents.
    Returns the top-n chunks most relevant to the query.
    """
    collection = _get_collection()
    embedder = _get_embedder()

    if collection.count() == 0:
        return "No documents have been ingested yet."

    if n_results is None:
        n_results = cfg.top_k

    query_embedding = embedder.encode(query).tolist()
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(n_results, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        relevance = round(1 - dist, 3)   # cosine distance → similarity
        chunks.append(
            f"[{meta['filename']} | page {meta['page']} | chunk {meta['chunk_index']} | relevance {relevance}]\n{doc}"
        )

    if not chunks:
        return "No relevant chunks found."

    return "\n\n---\n\n".join(chunks)


# ---------------------------------------------------------------------------
# Tool: summarize_document
# ---------------------------------------------------------------------------

def summarize_document(filename: str, max_chunks: int | None = None) -> str:
    """
    Retrieve chunks for a specific file (by filename).
    Returns them in chunk_index order so the agent can summarize the whole doc.
    """
    collection = _get_collection()

    results = collection.get(
        where={"filename": filename},
        include=["documents", "metadatas"],
    )

    if not results["ids"]:
        all_meta = collection.get(include=["metadatas"])["metadatas"]
        known = sorted({m["filename"] for m in all_meta})
        matches = [f for f in known if filename.lower() in f.lower()]
        if len(matches) == 1:
            return summarize_document(matches[0], max_chunks)
        return (
            f"No document found with filename '{filename}'. "
            f"Known files: {known}"
        )

    # Sort by chunk_index so the content reads in order
    paired = sorted(
        zip(results["documents"], results["metadatas"]),
        key=lambda x: x[1]["chunk_index"],
    )
    total = len(paired)
    if max_chunks is not None:
        paired = paired[:max_chunks]
    shown = len(paired)
    suffix = f"{shown} of {total} chunks" if max_chunks is not None and shown < total else f"{shown} chunks"
    header = f"=== {filename} ({suffix}) ===\n"
    body = "\n\n".join(
        f"[chunk {meta['chunk_index']} | page {meta['page']}]\n{doc}"
        for doc, meta in paired
    )
    return header + body


# ---------------------------------------------------------------------------
# Tool: list_documents
# ---------------------------------------------------------------------------

def list_documents() -> str:
    """List all ingested document filenames with chunk counts."""
    collection = _get_collection()

    if collection.count() == 0:
        return "No documents have been ingested yet."

    all_meta = collection.get(include=["metadatas"])["metadatas"]

    # Count chunks per file
    counts: dict[str, int] = {}
    for meta in all_meta:
        counts[meta["filename"]] = counts.get(meta["filename"], 0) + 1

    lines = [f"**{fname}**: {n} chunks  " for fname, n in sorted(counts.items())]
    return f"### **{len(counts)} document(s) in store:**\n\n" + "\n".join(lines)


# ---------------------------------------------------------------------------
# Tool: query_csv
# ---------------------------------------------------------------------------

def query_csv(
    filename: str,
    filter_column: str | None = None,
    filter_value: str | None = None,
    group_by: str | None = None,
    row_number: int | None = None,
) -> str:
    """
    Structured aggregation over a CSV file on disk.

    Modes (combinable):
      - row_number               → return a single row by 1-based position (exclusive — other params ignored)
      - No args beyond filename  → return column names and row count
      - filter_column + filter_value → count + sample rows matching the filter
      - group_by                 → count rows per unique value of that column
      - filter + group_by        → filter first, then group the matching rows
    """
    docs_path = Path(cfg.docs_dir) / filename
    if not docs_path.resolve().is_relative_to(Path(cfg.docs_dir).resolve()):
        return f"Invalid filename '{filename}'."
    if not docs_path.exists():
        matches = list(Path(cfg.docs_dir).glob(f"*{filename}*"))
        if len(matches) == 1:
            docs_path = matches[0]
            filename = docs_path.name
        elif not matches:
            return f"CSV file '{filename}' not found in '{cfg.docs_dir}'."
        else:
            names = [m.name for m in matches]
            return f"Ambiguous filename '{filename}'. Matches: {names}"

    with open(docs_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        return f"'{filename}' is empty or has no data rows."

    columns = list(rows[0].keys())
    total = len(rows)

    # Row lookup by position (1-based)
    if row_number is not None:
        if not (1 <= row_number <= total):
            return f"Row {row_number} is out of range. '{filename}' has {total} rows (1–{total})."
        row = rows[row_number - 1]
        lines = [f"  {k}: {v}" for k, v in row.items()]
        return f"**{filename}** — row {row_number} of {total}:\n" + "\n".join(lines)

    # Schema-only query
    if filter_column is None and group_by is None:
        return f"**{filename}** — {total} rows\nColumns: {', '.join(columns)}"

    # Validate requested columns before doing any work
    for col, label in ((filter_column, "filter_column"), (group_by, "group_by")):
        if col is not None and col not in columns:
            return f"Column '{col}' not found. Available columns: {columns}"

    # Apply filter
    working = rows
    if filter_column is not None and filter_value is not None:
        needle = filter_value.lower()
        working = [r for r in working if needle in r[filter_column].lower()]

    # Group-by
    if group_by is not None:
        counts: dict[str, int] = {}
        for r in working:
            key = r[group_by].strip() or "(empty)"
            counts[key] = counts.get(key, 0) + 1
        sorted_counts = sorted(counts.items(), key=lambda x: -x[1])
        cap = 20
        lines = [f"  {k}: {v}" for k, v in sorted_counts[:cap]]
        overflow = f"\n  *(showing top {cap} of {len(counts)} values)*" if len(counts) > cap else ""
        header = f"**{filename}** — grouped by '{group_by}'"
        if filter_column and filter_value:
            header += f" (filtered: {filter_column}='{filter_value}', {len(working)} of {total} rows)"
        return header + "\n" + "\n".join(lines) + overflow

    # Filter-only — return count and a sample
    sample = working[:5]
    sample_lines = [
        "  " + ", ".join(f"{k}: {v}" for k, v in r.items() if v)
        for r in sample
    ]
    return (
        f"**{filename}** — {len(working)} of {total} rows match "
        f"(filter: {filter_column}='{filter_value}')\n"
        f"Sample (up to 5 rows):\n" + "\n".join(sample_lines)
    )


# ---------------------------------------------------------------------------
# Registry — name → callable, used by the agent loop's dispatcher
# ---------------------------------------------------------------------------

TOOL_REGISTRY: dict[str, Callable[..., str]] = {
    "search_documents":   search_documents,
    "summarize_document": summarize_document,
    "list_documents":     list_documents,
    "query_csv":          query_csv,
}


# ---------------------------------------------------------------------------
# JSON schemas passed to the LLM — defines when/how to call each tool
# ---------------------------------------------------------------------------

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": (
                "Semantic search over all ingested documents. "
                "Call this to find chunks relevant to any topic or question. "
                "You can call it multiple times with different queries to gather "
                "information from different angles before answering."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query. Use specific, targeted phrases.",
                    },
                    "n_results": {
                        "type": "integer",
                        "description": "Number of chunks to retrieve (default: cfg.top_k, max 10).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "summarize_document",
            "description": (
                "Retrieve the full text of a specific document by filename. "
                "Use this when you need to understand an entire document's content, "
                "not just a few relevant passages."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {
                        "type": "string",
                        "description": "The exact filename. Use list_documents() first if unsure.",
                    },
                    "max_chunks": {
                        "type": "integer",
                        "description": (
                            "Maximum number of chunks to return. Use 5-10 for brief "
                            "overviews to avoid context overflow when summarizing "
                            "multiple documents. Omit to get the full document."
                        ),
                    },
                },
                "required": ["filename"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_documents",
            "description": (
                "List all ingested documents and their chunk counts. "
                "Call this first when you need to know what files are available."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_csv",
            "description": (
                "Count, filter, group, or fetch rows from a CSV file on disk. "
                "Use for structured data questions (counts, groupings, row lookups). "
                "Call with filename only first to discover columns and row count."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {
                        "type": "string",
                        "description": "CSV filename. Use list_documents() if unsure of the name.",
                    },
                    "filter_column": {
                        "type": "string",
                        "description": "Column name to filter on.",
                    },
                    "filter_value": {
                        "type": "string",
                        "description": "Value to match (case-insensitive, partial). Requires filter_column.",
                    },
                    "group_by": {
                        "type": "string",
                        "description": "Column to group by and count unique values.",
                    },
                    "row_number": {
                        "type": "integer",
                        "description": "1-based row index. Returns that single row. Exclusive — all other params are ignored when set.",
                    },
                },
                "required": ["filename"],
            },
        },
    },
]
