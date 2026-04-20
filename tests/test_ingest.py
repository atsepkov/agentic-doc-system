import pytest
from pathlib import Path
from unittest.mock import MagicMock
from langchain_core.documents import Document

from ingest import _sha256, _chunk_documents, _load_file, ingest_file, LOADER_MAP
from langchain_community.document_loaders import PyPDFLoader, TextLoader, CSVLoader, Docx2txtLoader


# ---------------------------------------------------------------------------
# _sha256
# ---------------------------------------------------------------------------

def test_sha256_deterministic():
    assert _sha256("hello") == _sha256("hello")


def test_sha256_distinct():
    assert _sha256("hello") != _sha256("world")


def test_sha256_length():
    assert len(_sha256("any text")) == 16


def test_sha256_empty_string():
    result = _sha256("")
    assert isinstance(result, str)
    assert len(result) == 16


# ---------------------------------------------------------------------------
# LOADER_MAP — R1: multi file type support
# ---------------------------------------------------------------------------

def test_loader_map_has_required_extensions():
    required = {".pdf", ".txt", ".md", ".csv", ".docx"}
    assert required.issubset(set(LOADER_MAP.keys()))


def test_loader_map_pdf_is_pypdf():
    assert LOADER_MAP[".pdf"] is PyPDFLoader


def test_loader_map_txt_is_textloader():
    assert LOADER_MAP[".txt"] is TextLoader


def test_loader_map_md_is_textloader():
    assert LOADER_MAP[".md"] is TextLoader


def test_loader_map_csv_is_csvloader():
    assert LOADER_MAP[".csv"] is CSVLoader


def test_loader_map_docx_is_docx2txt():
    assert LOADER_MAP[".docx"] is Docx2txtLoader


# ---------------------------------------------------------------------------
# _load_file
# ---------------------------------------------------------------------------

def test_load_file_unsupported_extension(tmp_path, capsys):
    f = tmp_path / "data.xyz"
    f.write_text("content")
    result = _load_file(f)
    assert result == []
    assert "skip" in capsys.readouterr().out.lower()


def test_load_file_unreadable(tmp_path, capsys):
    f = tmp_path / "missing.txt"
    result = _load_file(f)
    assert result == []
    assert "error" in capsys.readouterr().out.lower()


def test_load_file_txt(tmp_path):
    f = tmp_path / "sample.txt"
    f.write_text("Hello world. This is a test document.")
    docs = _load_file(f)
    assert len(docs) >= 1
    assert "Hello world" in docs[0].page_content


def test_load_file_md(tmp_path):
    f = tmp_path / "readme.md"
    f.write_text("# Title\n\nSome markdown content here.")
    docs = _load_file(f)
    assert len(docs) >= 1


def test_load_file_csv(tmp_path):
    f = tmp_path / "data.csv"
    f.write_text("name,age\nAlice,30\nBob,25\n")
    docs = _load_file(f)
    assert len(docs) >= 1


# ---------------------------------------------------------------------------
# _chunk_documents — R4: metadata preservation
# ---------------------------------------------------------------------------

def _make_doc(text, page=0):
    return Document(page_content=text, metadata={"page": page})


def test_chunk_documents_has_required_metadata_keys():
    doc = _make_doc("A" * 600)
    chunks = _chunk_documents([doc], Path("test.txt"))
    assert len(chunks) > 0
    for chunk in chunks:
        assert "filename" in chunk
        assert "chunk_index" in chunk
        assert "page" in chunk
        assert "text" in chunk
        assert "chunk_id" in chunk


def test_chunk_documents_filename_matches_path():
    doc = _make_doc("Some content here.")
    chunks = _chunk_documents([doc], Path("myfile.pdf"))
    for chunk in chunks:
        assert chunk["filename"] == "myfile.pdf"


def test_chunk_documents_chunk_index_sequential():
    doc = _make_doc("word " * 300)
    chunks = _chunk_documents([doc], Path("f.txt"))
    indices = [c["chunk_index"] for c in chunks]
    assert indices == list(range(len(indices)))


def test_chunk_documents_page_preserved():
    doc = _make_doc("content", page=5)
    chunks = _chunk_documents([doc], Path("f.pdf"))
    for chunk in chunks:
        assert chunk["page"] == 5


def test_chunk_documents_empty_chunks_filtered():
    doc = _make_doc("   \n\n   ")
    chunks = _chunk_documents([doc], Path("f.txt"))
    assert all(c["text"].strip() for c in chunks)


def test_chunk_documents_chunk_id_format():
    doc = _make_doc("content")
    chunks = _chunk_documents([doc], Path("myfile.txt"))
    for i, chunk in enumerate(chunks):
        assert chunk["chunk_id"].startswith(f"myfile.txt::chunk{i}::")


def test_chunk_documents_overlap_shared_content():
    long_text = "The quick brown fox jumps over the lazy dog. " * 30
    doc = _make_doc(long_text)
    chunks = _chunk_documents([doc], Path("f.txt"))
    if len(chunks) >= 2:
        end_of_first = chunks[0]["text"][-30:]
        assert end_of_first in chunks[1]["text"] or chunks[1]["text"][:30] in chunks[0]["text"]


def test_chunk_indices_are_sequential_across_pages():
    """chunk_index must not reset to 0 on each new LangChain Document (e.g. each PDF page)."""
    docs = [
        Document(page_content="alpha beta gamma delta", metadata={"page": 0}),
        Document(page_content="epsilon zeta eta theta", metadata={"page": 1}),
    ]
    chunks = _chunk_documents(docs, Path("multi.pdf"))
    indices = [c["chunk_index"] for c in chunks]
    assert indices == list(range(len(chunks))), f"Expected sequential indices, got {indices}"


# ---------------------------------------------------------------------------
# ingest_file — R5, R6
# ---------------------------------------------------------------------------

@pytest.fixture
def txt_fixture(tmp_path):
    f = tmp_path / "article.txt"
    f.write_text("word " * 300)
    return f


def test_ingest_file_stores_chunks(txt_fixture, ephemeral_collection, mock_embedder):
    result = ingest_file(txt_fixture, ephemeral_collection, mock_embedder)
    assert result["new"] > 0
    assert result["skipped"] == 0
    assert ephemeral_collection.count() == result["new"]


def test_ingest_file_metadata_in_store(txt_fixture, ephemeral_collection, mock_embedder):
    ingest_file(txt_fixture, ephemeral_collection, mock_embedder)
    stored = ephemeral_collection.get(include=["metadatas"])
    for meta in stored["metadatas"]:
        assert "filename" in meta
        assert "chunk_index" in meta
        assert "page" in meta


def test_ingest_file_dedup_skips_on_second_run(txt_fixture, ephemeral_collection, mock_embedder):
    r1 = ingest_file(txt_fixture, ephemeral_collection, mock_embedder)
    r2 = ingest_file(txt_fixture, ephemeral_collection, mock_embedder)
    assert r2["new"] == 0
    assert r2["skipped"] == r1["new"]


def test_ingest_file_force_reingest(txt_fixture, ephemeral_collection, mock_embedder):
    r1 = ingest_file(txt_fixture, ephemeral_collection, mock_embedder)
    r2 = ingest_file(txt_fixture, ephemeral_collection, mock_embedder, force=True)
    assert r2["new"] == r1["new"]


def test_ingest_file_returns_summary_keys(txt_fixture, ephemeral_collection, mock_embedder):
    result = ingest_file(txt_fixture, ephemeral_collection, mock_embedder)
    assert "filename" in result
    assert "total_chunks" in result
    assert "new" in result
    assert "skipped" in result


def test_ingest_file_empty_file(tmp_path, ephemeral_collection, mock_embedder):
    f = tmp_path / "empty.txt"
    f.write_text("")
    result = ingest_file(f, ephemeral_collection, mock_embedder)
    assert result["new"] == 0
    assert result["total_chunks"] == 0
