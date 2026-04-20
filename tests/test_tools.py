import csv
import json
import pytest
import numpy as np

from conftest import seed_collection
import tools
from tools import (
    list_documents,
    search_documents,
    summarize_document,
    query_csv,
    TOOL_REGISTRY,
    TOOL_DEFINITIONS,
)


# ---------------------------------------------------------------------------
# list_documents
# ---------------------------------------------------------------------------

def test_list_documents_empty(patched_tools):
    result = list_documents()
    assert "no documents" in result.lower()


def test_list_documents_returns_filenames(patched_tools):
    seed_collection(patched_tools, [
        ("chunk text a", "alpha.pdf", 0, 0),
        ("chunk text b", "alpha.pdf", 0, 1),
        ("chunk text c", "beta.txt", 0, 0),
    ])
    result = list_documents()
    assert "alpha.pdf" in result
    assert "beta.txt" in result


def test_list_documents_shows_chunk_counts(patched_tools):
    seed_collection(patched_tools, [
        ("c1", "doc.pdf", 0, 0),
        ("c2", "doc.pdf", 0, 1),
        ("c3", "doc.pdf", 0, 2),
    ])
    result = list_documents()
    assert "3" in result


def test_list_documents_returns_string(patched_tools):
    assert isinstance(list_documents(), str)


# ---------------------------------------------------------------------------
# search_documents — R7: retrieval tool
# ---------------------------------------------------------------------------

def test_search_documents_empty_collection(patched_tools):
    result = search_documents("anything")
    assert "no documents" in result.lower()


def test_search_documents_returns_results(patched_tools):
    seed_collection(patched_tools, [
        ("The economy grew at 3% last quarter.", "report.pdf", 1, 0),
        ("Interest rates were raised by the central bank.", "report.pdf", 1, 1),
        ("Inflation remains a key concern.", "report.pdf", 2, 0),
    ])
    result = search_documents("economy", n_results=2)
    assert "report.pdf" in result


def test_search_documents_result_contains_metadata_format(patched_tools):
    seed_collection(patched_tools, [
        ("Some document text.", "file.txt", 0, 0),
    ])
    result = search_documents("document")
    assert "file.txt" in result
    assert "page" in result
    assert "chunk" in result
    assert "relevance" in result


def test_search_documents_n_results_respected(patched_tools):
    seed_collection(patched_tools, [
        (f"chunk number {i}", "multi.txt", 0, i) for i in range(5)
    ])
    result = search_documents("chunk", n_results=2)
    assert result.count("[multi.txt") <= 2


def test_search_documents_returns_string(patched_tools):
    seed_collection(patched_tools, [("text", "f.txt", 0, 0)])
    assert isinstance(search_documents("text"), str)


# ---------------------------------------------------------------------------
# summarize_document — R8: additional tool
# ---------------------------------------------------------------------------

def test_summarize_unknown_filename(patched_tools):
    seed_collection(patched_tools, [("text", "real.pdf", 0, 0)])
    result = summarize_document("ghost.pdf")
    assert "ghost.pdf" in result
    assert "real.pdf" in result


def test_summarize_returns_chunks_in_order(patched_tools):
    seed_collection(patched_tools, [
        ("chunk zero", "ordered.txt", 0, 0),
        ("chunk one", "ordered.txt", 0, 1),
        ("chunk two", "ordered.txt", 0, 2),
    ])
    result = summarize_document("ordered.txt")
    assert result.index("chunk zero") < result.index("chunk one") < result.index("chunk two")


def test_summarize_header_present(patched_tools):
    seed_collection(patched_tools, [("content", "report.pdf", 0, 0)])
    result = summarize_document("report.pdf")
    assert "report.pdf" in result
    assert "chunk" in result.lower() or "===" in result


def test_summarize_max_chunks_limits_output(patched_tools):
    seed_collection(patched_tools, [
        (f"chunk {i}", "long.txt", 0, i) for i in range(5)
    ])
    full = summarize_document("long.txt")
    limited = summarize_document("long.txt", max_chunks=2)
    assert "chunk 0" in limited
    assert "chunk 1" in limited
    assert "chunk 4" not in limited
    assert len(limited) < len(full)


def test_summarize_empty_collection(patched_tools):
    result = summarize_document("anything.txt")
    assert isinstance(result, str)
    assert len(result) > 0


# ---------------------------------------------------------------------------
# TOOL_REGISTRY sanity
# ---------------------------------------------------------------------------

def test_tool_registry_has_all_tools():
    expected = {"search_documents", "summarize_document", "list_documents", "query_csv"}
    assert expected == set(TOOL_REGISTRY.keys())


def test_tool_registry_values_are_callable():
    for name, fn in TOOL_REGISTRY.items():
        assert callable(fn), f"{name} is not callable"


# ---------------------------------------------------------------------------
# TOOL_DEFINITIONS schema sanity
# ---------------------------------------------------------------------------

def test_tool_definitions_count():
    assert len(TOOL_DEFINITIONS) == 4


def test_tool_definitions_all_have_function_type():
    for td in TOOL_DEFINITIONS:
        assert td["type"] == "function"
        assert "name" in td["function"]


def test_tool_definitions_names_match_registry():
    schema_names = {td["function"]["name"] for td in TOOL_DEFINITIONS}
    assert schema_names == set(TOOL_REGISTRY.keys())


def test_search_documents_schema_requires_query():
    schema = next(td for td in TOOL_DEFINITIONS if td["function"]["name"] == "search_documents")
    assert "query" in schema["function"]["parameters"]["required"]


def test_summarize_document_schema_has_max_chunks():
    schema = next(td for td in TOOL_DEFINITIONS if td["function"]["name"] == "summarize_document")
    assert "max_chunks" in schema["function"]["parameters"]["properties"]


def test_summarize_document_schema_requires_filename():
    schema = next(td for td in TOOL_DEFINITIONS if td["function"]["name"] == "summarize_document")
    assert "filename" in schema["function"]["parameters"]["required"]
    assert "max_chunks" not in schema["function"]["parameters"]["required"]


# ---------------------------------------------------------------------------
# Bug regression tests (TDD: written before the fix, must fail first)
# ---------------------------------------------------------------------------

def test_summarize_document_partial_filename_match(patched_tools):
    """summarize_document('apa') must resolve to 'apa.pdf' via partial match."""
    seed_collection(patched_tools, [
        ("Some content about food deprivation.", "apa.pdf", 0, 0),
    ])
    result = summarize_document("apa")
    assert "No document found" not in result
    assert "food deprivation" in result


def test_search_documents_respects_top_k(patched_tools, monkeypatch):
    """search_documents default n_results must come from cfg.top_k, not a hardcoded 5."""
    import tools as tools_module
    monkeypatch.setattr(tools_module.cfg, "top_k", 2)
    seed_collection(patched_tools, [
        ("Doc one content.", "a.txt", 0, 0),
        ("Doc two content.", "b.txt", 0, 0),
        ("Doc three content.", "c.txt", 0, 0),
    ])
    result = search_documents("content")
    # 2 chunks → 1 separator; 3 chunks → 2 separators
    assert result.count("---") == 1, f"Expected 1 separator (2 results), got:\n{result}"


def test_summarize_document_header_shows_truncation(patched_tools):
    """Header must show 'N of M chunks' when max_chunks truncates output."""
    seed_collection(patched_tools, [
        (f"Chunk {i} content.", "long.pdf", 0, i) for i in range(10)
    ])
    result = summarize_document("long.pdf", max_chunks=3)
    assert "3 of 10" in result, f"Expected truncation indicator in header, got:\n{result[:200]}"


# ---------------------------------------------------------------------------
# query_csv
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_csv(tmp_path, monkeypatch):
    """Write a small CSV to a temp dir and point cfg.docs_dir there."""
    rows = [
        {"Name": "Acme Corp",    "Industry": "Technology", "Country": "US", "Founded": "2001"},
        {"Name": "Globex",       "Industry": "Technology", "Country": "UK", "Founded": "1998"},
        {"Name": "Initech",      "Industry": "Finance",    "Country": "US", "Founded": "2005"},
        {"Name": "Umbrella",     "Industry": "Healthcare", "Country": "DE", "Founded": "1999"},
        {"Name": "Soylent Corp", "Industry": "Finance",    "Country": "US", "Founded": "2010"},
    ]
    csv_path = tmp_path / "sample.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    monkeypatch.setattr(tools.cfg, "docs_dir", str(tmp_path))
    return csv_path


def test_query_csv_schema_returns_columns_and_count(sample_csv):
    result = query_csv("sample.csv")
    assert "5 rows" in result
    assert "Industry" in result
    assert "Country" in result


def test_query_csv_filter_by_value(sample_csv):
    result = query_csv("sample.csv", filter_column="Industry", filter_value="Technology")
    assert "2 of 5" in result
    assert "Technology" in result


def test_query_csv_group_by(sample_csv):
    result = query_csv("sample.csv", group_by="Industry")
    assert "Finance: 2" in result
    assert "Technology: 2" in result
    assert "Healthcare: 1" in result


def test_query_csv_filter_and_group_combined(sample_csv):
    result = query_csv("sample.csv", filter_column="Country", filter_value="US", group_by="Industry")
    assert "Finance: 2" in result
    assert "Technology: 1" in result
    assert "UK" not in result


def test_query_csv_case_insensitive_filter(sample_csv):
    result = query_csv("sample.csv", filter_column="Industry", filter_value="technology")
    assert "2 of 5" in result


def test_query_csv_unknown_column_returns_error(sample_csv):
    result = query_csv("sample.csv", filter_column="NonExistent", filter_value="x")
    assert "not found" in result.lower()
    assert "Industry" in result  # lists available columns


def test_query_csv_file_not_found_returns_error(sample_csv):
    result = query_csv("ghost.csv")
    assert "not found" in result.lower()


def test_query_csv_partial_filename_match(sample_csv):
    result = query_csv("sample")
    assert "5 rows" in result


def test_query_csv_row_number(sample_csv):
    result = query_csv("sample.csv", row_number=2)
    assert "row 2 of 5" in result
    assert "Globex" in result


def test_query_csv_row_number_out_of_range(sample_csv):
    result = query_csv("sample.csv", row_number=99)
    assert "out of range" in result.lower()


# ---------------------------------------------------------------------------
# query_csv schema sanity
# ---------------------------------------------------------------------------

def test_query_csv_schema_requires_only_filename():
    schema = next(td for td in TOOL_DEFINITIONS if td["function"]["name"] == "query_csv")
    assert schema["function"]["parameters"]["required"] == ["filename"]
    props = schema["function"]["parameters"]["properties"]
    assert "filter_column" in props
    assert "filter_value" in props
    assert "group_by" in props
