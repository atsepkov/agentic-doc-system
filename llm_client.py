"""
llm_client.py:   thin wrapper that returns an (OpenAI client, model_name) tuple.

All supported providers expose an OpenAI-compatible chat completions endpoint,
so the agent loop needs zero provider-specific code. Swap LLM_PROVIDER in .env

Supported providers
-------------------
openai    → api.openai.com            model: gpt-4o-mini
deepseek  → api.deepseek.com          model: deepseek-chat
gemini    → generativelanguage...     model: gemini-2.5-flash
groq      → api.groq.com/openai/v1    model: llama-3.3-70b-versatile
"""
from openai import OpenAI
from config import cfg


_PROVIDER_CONFIGS = {
    "openai": {
        "api_key_attr": "openai_api_key",
        "base_url": None,
        "model": "gpt-4o-mini",
    },
    "deepseek": {
        "api_key_attr": "deepseek_api_key",
        "base_url": "https://api.deepseek.com",
        "model": "deepseek-chat",
    },
    "gemini": {
        "api_key_attr": "gemini_api_key",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "model": "gemini-2.5-flash",
    },
    "groq": {
        "api_key_attr": "groq_api_key",
        "base_url": "https://api.groq.com/openai/v1",
        "model": "llama-3.3-70b-versatile",
    },
}


def get_llm_client(provider: str | None = None) -> tuple[OpenAI, str]:
    """
    Returns (client, model_name) for the given provider.
    Falls back to cfg.llm_provider if provider is None.

    Usage:
        client, model = get_llm_client()
        response = client.chat.completions.create(model=model, ...)
    """
    provider = provider or cfg.llm_provider
    if provider not in _PROVIDER_CONFIGS:
        raise ValueError(
            f"Unknown provider '{provider}'. "
            f"Choose from: {list(_PROVIDER_CONFIGS)}"
        )

    p = _PROVIDER_CONFIGS[provider]
    api_key = getattr(cfg, p["api_key_attr"])

    if not api_key:
        raise EnvironmentError(
            f"No API key found for provider '{provider}'. "
            f"Set {p['api_key_attr'].upper()} in your .env file."
        )

    client = OpenAI(api_key=api_key, base_url=p["base_url"])
    model = cfg.model or p["model"]
    return client, model
