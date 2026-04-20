"""
Config tests.

Config uses class-level dataclass defaults evaluated at import time, so
env-var-override tests must reload the module after patching os.environ.
The reset_config autouse fixture ensures module state is restored after each test.
"""
import importlib
import pytest
import config as config_module
from config import Config


@pytest.fixture(autouse=True)
def reset_config():
    yield
    importlib.reload(config_module)


def _fresh(monkeypatch, **env):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    importlib.reload(config_module)
    return config_module.Config()


# ---------------------------------------------------------------------------
# Default values
# ---------------------------------------------------------------------------

def test_default_chunk_size():
    assert Config.__dataclass_fields__["chunk_size"].default == 512  # type: ignore[attr-defined]


def test_default_chunk_overlap():
    assert Config.__dataclass_fields__["chunk_overlap"].default == 64  # type: ignore[attr-defined]


def test_default_top_k():
    assert Config.__dataclass_fields__["top_k"].default == 5  # type: ignore[attr-defined]


def test_default_max_iterations():
    assert Config.__dataclass_fields__["max_iterations"].default == 8  # type: ignore[attr-defined]


def test_default_chroma_collection():
    assert Config.__dataclass_fields__["chroma_collection"].default == "documents"  # type: ignore[attr-defined]


def test_default_embedding_model():
    assert Config.__dataclass_fields__["embedding_model"].default == "all-MiniLM-L6-v2"  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Env var overrides (require reload)
# ---------------------------------------------------------------------------

def test_chunk_size_env_override(monkeypatch):
    cfg = _fresh(monkeypatch, CHUNK_SIZE="256")
    assert cfg.chunk_size == 256


def test_chunk_overlap_env_override(monkeypatch):
    cfg = _fresh(monkeypatch, CHUNK_OVERLAP="32")
    assert cfg.chunk_overlap == 32


def test_top_k_env_override(monkeypatch):
    cfg = _fresh(monkeypatch, TOP_K="10")
    assert cfg.top_k == 10


def test_max_iterations_env_override(monkeypatch):
    cfg = _fresh(monkeypatch, MAX_ITERATIONS="4")
    assert cfg.max_iterations == 4


def test_llm_provider_env_override(monkeypatch):
    cfg = _fresh(monkeypatch, LLM_PROVIDER="groq")
    assert cfg.llm_provider == "groq"


def test_api_key_env_override(monkeypatch):
    cfg = _fresh(monkeypatch, DEEPSEEK_API_KEY="sk-test-123")
    assert cfg.deepseek_api_key == "sk-test-123"


def test_invalid_int_raises(monkeypatch):
    monkeypatch.setenv("CHUNK_SIZE", "not_a_number")
    with pytest.raises(ValueError):
        importlib.reload(config_module)


def test_chroma_persist_dir_override(monkeypatch):
    cfg = _fresh(monkeypatch, CHROMA_PERSIST_DIR="/tmp/mydb")
    assert cfg.chroma_persist_dir == "/tmp/mydb"
