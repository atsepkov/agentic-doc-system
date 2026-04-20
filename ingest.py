"""
ingest.py:   document ingestion pipeline.

What happens here
-----------------
1. Load file with the right LangChain loader (PDF, TXT, MD, CSV, DOCX)
2. Split into overlapping chunks, preserving metadata
3. Embed each chunk locally with sentence-transformers
4. Upsert into ChromaDB — skip chunks whose SHA-256 hash is already stored
   (duplicate detection at the chunk level, not just the file level)

Usage
-----
    # Ingest a single file
    python ingest.py --path docs/apa.pdf

    # Ingest an entire folder (recursive)
    python ingest.py --path docs/

    # Force re-ingestion even if already present
    python ingest.py --path docs/ --force
"""
import argparse
import hashlib
import sys
from pathlib import Path

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

# LangChain loaders — used only here, not in the agent
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    CSVLoader,
    Docx2txtLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import cfg

# ---------------------------------------------------------------------------
# Loader registry — maps file extension → LangChain loader class
# ---------------------------------------------------------------------------
LOADER_MAP = {
    ".pdf":  PyPDFLoader,
    ".txt":  TextLoader,
    ".md":   TextLoader,
    ".csv":  CSVLoader,
    ".docx": Docx2txtLoader,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sha256(text: str) -> str:
    """Deterministic content hash used for duplicate detection."""
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _load_file(path: Path) -> list:
    """Load a file and return a list of LangChain Document objects."""
    suffix = path.suffix.lower()
    loader_cls = LOADER_MAP.get(suffix)
    if loader_cls is None:
        print(f"  [skip] unsupported file type: {path.name}")
        return []
    try:
        loader = loader_cls(str(path))
        return loader.load()
    except Exception as e:
        print(f"  [error] failed to load {path.name}: {e}")
        return []


def _chunk_documents(docs: list, source_path: Path) -> list[dict]:
    """
    Split LangChain Documents into chunks and return plain dicts with:
      - text       : chunk content
      - chunk_id   : "filename::chunkN::hash"
      - filename   : original filename
      - chunk_index: int
      - page       : page number if available (PDFs), else 0
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = []
    chunk_counter = 0
    for doc in docs:
        splits = splitter.split_text(doc.page_content)
        page = doc.metadata.get("page", 0)
        for text in splits:
            if not text.strip():
                continue
            content_hash = _sha256(text)
            chunks.append({
                "text": text,
                "chunk_id": f"{source_path.name}::chunk{chunk_counter}::{content_hash}",
                "filename": source_path.name,
                "chunk_index": chunk_counter,
                "page": int(page) if str(page).strip().isdigit() else 0,
            })
            chunk_counter += 1
    return chunks


# ---------------------------------------------------------------------------
# Core ingestion function
# ---------------------------------------------------------------------------

def ingest_file(
    path: Path,
    collection: chromadb.Collection,
    embedder: SentenceTransformer,
    force: bool = False,
) -> dict:
    """
    Ingest a single file into ChromaDB.
    Returns a summary dict: {filename, total_chunks, new, skipped}.
    """
    print(f"\nIngesting: {path.name}")

    docs = _load_file(path)
    if not docs:
        return {"filename": path.name, "total_chunks": 0, "new": 0, "skipped": 0}

    chunks = _chunk_documents(docs, path)
    print(f"  → {len(chunks)} chunks after splitting")

    # --- Duplicate detection ---
    # ChromaDB get() is cheap; check which IDs already exist
    existing_ids: set[str] = set()
    if not force and chunks:
        all_ids = [c["chunk_id"] for c in chunks]
        result = collection.get(ids=all_ids, include=[])
        existing_ids = set(result["ids"])

    new_chunks = [c for c in chunks if c["chunk_id"] not in existing_ids]
    skipped = len(chunks) - len(new_chunks)

    if skipped:
        print(f"  → {skipped} chunks already in store, skipping")

    if not new_chunks:
        return {"filename": path.name, "total_chunks": len(chunks), "new": 0, "skipped": skipped}

    # --- Embed new chunks ---
    texts = [c["text"] for c in new_chunks]
    print(f"  → embedding {len(new_chunks)} new chunks…", end="", flush=True)
    embeddings = embedder.encode(texts, show_progress_bar=False).tolist()
    print(" done")

    # --- Upsert into ChromaDB ---
    collection.upsert(
        ids=[c["chunk_id"] for c in new_chunks],
        documents=texts,
        embeddings=embeddings,
        metadatas=[
            {
                "filename":    c["filename"],
                "chunk_index": c["chunk_index"],
                "page":        c["page"],
            }
            for c in new_chunks
        ],
    )

    return {
        "filename":     path.name,
        "total_chunks": len(chunks),
        "new":          len(new_chunks),
        "skipped":      skipped,
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Ingest documents into ChromaDB")
    parser.add_argument("--path", required=True, help="File or folder to ingest")
    parser.add_argument(
        "--force", action="store_true",
        help="Re-ingest even if chunks already exist"
    )
    args = parser.parse_args()

    target = Path(args.path)
    if not target.exists():
        print(f"Error: path does not exist: {target}")
        sys.exit(1)

    # --- Init ChromaDB (persistent, local) ---
    chroma_client = chromadb.PersistentClient(
        path=cfg.chroma_persist_dir,
        settings=Settings(anonymized_telemetry=False),
    )
    collection = chroma_client.get_or_create_collection(
        name=cfg.chroma_collection,
        metadata={"hnsw:space": "cosine", "embedding_model": cfg.embedding_model},
    )
    stored_model = collection.metadata.get("embedding_model")
    if stored_model and stored_model != cfg.embedding_model:
        print(
            f"Error: collection was built with '{stored_model}' embeddings but "
            f"EMBEDDING_MODEL is '{cfg.embedding_model}'. "
            f"Run with --force and re-ingest, or delete '{cfg.chroma_persist_dir}' to reset."
        )
        sys.exit(1)

    # --- Init local embedder ---
    print(f"Loading embedding model: {cfg.embedding_model}")
    embedder = SentenceTransformer(cfg.embedding_model)

    # --- Collect files ---
    if target.is_file():
        files = [target]
    else:
        files = [
            p for p in target.rglob("*")
            if p.is_file() and p.suffix.lower() in LOADER_MAP
        ]

    if not files:
        print("No supported files found.")
        sys.exit(0)

    print(f"\nFound {len(files)} file(s) to process")

    # --- Ingest each file ---
    results = []
    for f in files:
        result = ingest_file(f, collection, embedder, force=args.force)
        results.append(result)

    # --- Summary ---
    print("\n" + "=" * 50)
    print("Ingestion summary")
    print("=" * 50)
    total_new = 0
    for r in results:
        print(
            f"  {r['filename']:40s}  "
            f"{r['new']:3d} new / {r['total_chunks']:3d} total chunks"
        )
        total_new += r["new"]

    collection_count = collection.count()
    print(f"\nCollection '{cfg.chroma_collection}' now has {collection_count} chunks total")
    print(f"Added {total_new} new chunks in this run")


if __name__ == "__main__":
    main()
