from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path

# Edit local, non-secret defaults here. Credentials come from environment variables.
CONFIG = {
    "provider": {
        "model": "openai:Qwen/Qwen3-32B",
        "base_url": "https://api.siliconflow.cn/v1",
        "api_key_env": "SILICONFLOW_API_KEY",
    },
    "validation": {
        "database": "example.db",
        "questions": "traces.jsonl",
        "output": "validation_traces.jsonl",
        "limit": None,
    },
    "runtime": {
        "request_timeout": 30.0,
        "max_iterations": 8,
        "enable_thinking": False,
    },
    "retry": {
        "rate_limit_retries": 3,
        "base_delay": 5.0,
        "request_delay": 1.0,
    },
}

_PROVIDER_API_KEY_ENV = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "google": "GOOGLE_API_KEY",
    "azure": "AZURE_OPENAI_API_KEY",
    "siliconflow": "SILICONFLOW_API_KEY",
}


def load_config() -> dict:
    """Return an independent copy of the defaults defined in this module."""
    return deepcopy(CONFIG)


def _setting(section: str, key: str, default=None):
    section_data = load_config().get(section, {})
    if not isinstance(section_data, dict):
        raise ValueError(f"Config section {section!r} must be a mapping")
    return section_data.get(key, default)


def get_db_path(value: str | Path | None = None) -> Path:
    return Path(value) if value is not None else Path(_setting("validation", "database"))


def get_question_path(value: str | Path | None = None) -> Path:
    return Path(value) if value is not None else Path(_setting("validation", "questions"))


def get_model_name(value: str | None = None) -> str:
    return value or str(_setting("provider", "model"))


def get_validation_path(key: str) -> Path | None:
    value = _setting("validation", key)
    return Path(value) if value is not None else None


def get_validation_setting(key: str):
    return _setting("validation", key)


def get_runtime_setting(key: str):
    return _setting("runtime", key)


def get_retry_setting(key: str):
    return _setting("retry", key)


def get_openai_compatible_base_url(model: str | None = None) -> str | None:
    """Return the endpoint for an OpenAI-compatible model."""
    resolved_model = (model or get_model_name()).lower()
    if "siliconflow" in resolved_model or "qwen" in resolved_model:
        return os.environ.get("SILICONFLOW_BASE_URL") or str(
            _setting("provider", "base_url")
        )
    if resolved_model.startswith("openai"):
        return os.environ.get("OPENAI_BASE_URL") or str(
            _setting("provider", "base_url")
        )
    return None


def get_api_key(model: str | None = None) -> str | None:
    """Resolve the provider credential from the environment."""
    resolved_model = (model or get_model_name()).lower()

    if "siliconflow" in resolved_model or "qwen" in resolved_model:
        return os.environ.get("SILICONFLOW_API_KEY") or os.environ.get("OPENAI_API_KEY")

    for prefix in ("openai", "anthropic", "google", "azure"):
        if resolved_model.startswith(prefix):
            return os.environ.get(_PROVIDER_API_KEY_ENV[prefix])

    return None


def apply_runtime_provider_env(model: str | None = None) -> None:
    """Populate OpenAI-compatible env vars using the local config values as the source of truth."""
    resolved_model = get_model_name(model)
    base_url = get_openai_compatible_base_url(resolved_model)
    if base_url:
        os.environ["OPENAI_BASE_URL"] = base_url
        os.environ["SILICONFLOW_BASE_URL"] = base_url

    api_key = get_api_key(resolved_model)
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key
        os.environ["SILICONFLOW_API_KEY"] = api_key
        os.environ["TEXT2SQL_API_KEY"] = api_key
