import pytest
from unittest.mock import patch, MagicMock

from llm_client import get_llm_client, _PROVIDER_CONFIGS


# ---------------------------------------------------------------------------
# Provider config sanity
# ---------------------------------------------------------------------------

def test_all_providers_have_required_keys():
    for name, cfg in _PROVIDER_CONFIGS.items():
        assert "api_key_attr" in cfg, f"{name} missing api_key_attr"
        assert "base_url" in cfg, f"{name} missing base_url"
        assert "model" in cfg, f"{name} missing model"


def test_supported_providers():
    assert "deepseek" in _PROVIDER_CONFIGS
    assert "gemini" in _PROVIDER_CONFIGS
    assert "groq" in _PROVIDER_CONFIGS


# ---------------------------------------------------------------------------
# get_llm_client — provider selection and error cases
# ---------------------------------------------------------------------------

def test_unknown_provider_raises_value_error():
    with pytest.raises(ValueError, match="Unknown provider"):
        get_llm_client("nonexistent")


def test_missing_api_key_raises_environment_error(monkeypatch):
    import importlib, config as config_module
    monkeypatch.setenv("DEEPSEEK_API_KEY", "")
    importlib.reload(config_module)
    cfg = config_module.Config()
    with patch("llm_client.cfg", cfg), \
         patch("llm_client.OpenAI", return_value=MagicMock()):
        with pytest.raises(EnvironmentError, match="No API key"):
            get_llm_client("deepseek")
    importlib.reload(config_module)


def test_valid_provider_returns_tuple(monkeypatch):
    import importlib, config as config_module
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-key")
    importlib.reload(config_module)
    cfg = config_module.Config()
    with patch("llm_client.cfg", cfg), \
         patch("llm_client.OpenAI", return_value=MagicMock()):
        client, model = get_llm_client("deepseek")
    importlib.reload(config_module)
    assert model == "deepseek-chat"
    assert client is not None


def test_deepseek_uses_correct_base_url(monkeypatch):
    import importlib, config as config_module
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    importlib.reload(config_module)
    cfg = config_module.Config()
    with patch("llm_client.cfg", cfg), \
         patch("llm_client.OpenAI", return_value=MagicMock()) as mock_openai:
        get_llm_client("deepseek")
    importlib.reload(config_module)
    call_kwargs = mock_openai.call_args.kwargs
    assert "deepseek.com" in call_kwargs["base_url"]


def test_gemini_uses_correct_base_url(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "gm-test")
    from config import Config
    cfg = Config()
    with patch("llm_client.cfg", cfg), \
         patch("llm_client.OpenAI", return_value=MagicMock()) as mock_openai:
        get_llm_client("gemini")
    call_kwargs = mock_openai.call_args.kwargs
    assert "googleapis" in call_kwargs["base_url"]


def test_groq_uses_correct_base_url(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gq-test")
    from config import Config
    cfg = Config()
    with patch("llm_client.cfg", cfg), \
         patch("llm_client.OpenAI", return_value=MagicMock()) as mock_openai:
        get_llm_client("groq")
    call_kwargs = mock_openai.call_args.kwargs
    assert "groq.com" in call_kwargs["base_url"]


def test_groq_returns_correct_model(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gq-test")
    from config import Config
    cfg = Config()
    with patch("llm_client.cfg", cfg), \
         patch("llm_client.OpenAI", return_value=MagicMock()):
        _, model = get_llm_client("groq")
    assert "llama" in model.lower()


def test_default_provider_from_config(monkeypatch):
    import importlib, config as config_module
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "gq-test")
    importlib.reload(config_module)
    cfg = config_module.Config()
    with patch("llm_client.cfg", cfg), \
         patch("llm_client.OpenAI", return_value=MagicMock()):
        _, model = get_llm_client()
    importlib.reload(config_module)
    assert "llama" in model.lower()
