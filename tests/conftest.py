import json
import uuid
import numpy as np
import pytest
import chromadb
from unittest.mock import MagicMock


@pytest.fixture
def ephemeral_collection():
    client = chromadb.EphemeralClient()
    # Unique name per test — EphemeralClient shares in-process global state
    col = client.create_collection(
        f"test_{uuid.uuid4().hex[:8]}",
        metadata={"hnsw:space": "cosine"},
    )
    yield col


@pytest.fixture
def mock_embedder():
    embedder = MagicMock()

    def fake_encode(texts, **kw):
        if isinstance(texts, str):
            return np.ones(384)
        return np.ones((len(texts), 384))

    embedder.encode.side_effect = fake_encode
    return embedder


@pytest.fixture
def patched_tools(ephemeral_collection, mock_embedder, monkeypatch):
    monkeypatch.setattr("tools._get_collection", lambda: ephemeral_collection)
    monkeypatch.setattr("tools._get_embedder", lambda: mock_embedder)
    return ephemeral_collection


def seed_collection(collection, docs):
    """Upsert test docs into a collection without a real embedder.

    docs: list of (text, filename, page, chunk_index)
    """
    collection.upsert(
        ids=[f"id_{i}" for i, _ in enumerate(docs)],
        documents=[d[0] for d in docs],
        embeddings=[np.ones(384).tolist() for _ in docs],
        metadatas=[
            {"filename": d[1], "page": d[2], "chunk_index": d[3]}
            for d in docs
        ],
    )


def make_stop_response(content="test answer"):
    """Fake OpenAI response with finish_reason='stop'."""
    response = MagicMock()
    response.choices[0].message.content = content
    response.choices[0].message.tool_calls = None
    response.choices[0].finish_reason = "stop"
    return response


def make_tool_response(tool_name, tool_args, tool_call_id="call_abc"):
    """Fake OpenAI response requesting a tool call."""
    tool_call = MagicMock()
    tool_call.id = tool_call_id
    tool_call.function.name = tool_name
    tool_call.function.arguments = json.dumps(tool_args)

    response = MagicMock()
    response.choices[0].message.content = None
    response.choices[0].message.tool_calls = [tool_call]
    response.choices[0].finish_reason = "tool_calls"
    return response
