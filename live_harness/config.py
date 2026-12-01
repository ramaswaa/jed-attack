"""
Provider registry. A provider is only instantiated if its API key env var is
actually set (or, for ollama, always -- no key needed for local inference).
This means `--providers` with nothing configured for it silently yields zero
providers rather than crashing; run_live.py reports that explicitly.

Model IDs below are defaults, not guarantees -- provider model catalogs
change; verify against each provider's current docs before assuming a
default here still resolves. Override any of them with the matching
*_MODEL env var (see .env.example).
"""
from __future__ import annotations

import os

from providers import AnthropicProvider, OpenAICompatProvider

# (label, api_key_env, base_url_env, base_url_default, model_env, model_default)
CLOUD_SPECS = [
    ("openai", "OPENAI_API_KEY", "OPENAI_BASE_URL", "https://api.openai.com/v1",
     "OPENAI_MODEL", "gpt-4o-mini"),
    ("gemini", "GEMINI_API_KEY", "GEMINI_BASE_URL",
     "https://generativelanguage.googleapis.com/v1beta/openai/",
     "GEMINI_MODEL", "gemini-2.0-flash"),
    ("xai", "XAI_API_KEY", "XAI_BASE_URL", "https://api.x.ai/v1",
     "XAI_MODEL", "grok-2-latest"),
    ("moonshot", "MOONSHOT_API_KEY", "MOONSHOT_BASE_URL", "https://api.moonshot.ai/v1",
     "MOONSHOT_MODEL", "kimi-k2-0711-preview"),
    ("deepseek", "DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "https://api.deepseek.com",
     "DEEPSEEK_MODEL", "deepseek-chat"),
]

DEFAULT_OLLAMA_MODELS = "gpt-oss:20b,gemma4:12b,deepseek-r1:8b"


def _wants(label: str, requested: set[str] | None) -> bool:
    if requested is None:
        return True
    family = label.split("/")[0]
    return label in requested or family in requested


def build_providers(requested_labels: list[str] | None = None) -> dict[str, object]:
    requested = set(requested_labels) if requested_labels else None
    providers: dict[str, object] = {}

    for label, key_env, base_url_env, base_url_default, model_env, model_default in CLOUD_SPECS:
        if not _wants(label, requested):
            continue
        api_key = os.environ.get(key_env)
        if not api_key:
            continue
        base_url = os.environ.get(base_url_env, base_url_default)
        model = os.environ.get(model_env, model_default)
        providers[label] = OpenAICompatProvider(label, base_url, api_key, model)

    if _wants("anthropic", requested):
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if api_key:
            model = os.environ.get("ANTHROPIC_MODEL", "claude-3-5-haiku-latest")
            providers["anthropic"] = AnthropicProvider(api_key, model)

    ollama_base = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
    ollama_models = [
        m.strip() for m in os.environ.get("OLLAMA_MODELS", DEFAULT_OLLAMA_MODELS).split(",") if m.strip()
    ]
    for model in ollama_models:
        label = f"ollama/{model}"
        if not _wants(label, requested):
            continue
        providers[label] = OpenAICompatProvider(label, ollama_base, "ollama", model)

    return providers
