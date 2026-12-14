"""Settings of the AI analyst: limits, provider, model and secrets.

Secrets (GROQ_API_KEY) come from the environment or from Streamlit secrets, never from code.
"""
from __future__ import annotations

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
CATALOG_PATH = PACKAGE_DIR / "catalog.json"
APP_DATA_DIR = PROJECT_ROOT / "app" / "data"

# ---------- limits
MAX_QUESTION_CHARS = 500
MAX_QUESTIONS_PER_SESSION = 5    # hosted mode; RA_MAX_QUESTIONS (env or secrets) overrides
MAX_SQL_RETRIES = 2              # after the first attempt
ROW_LIMIT = 1000
QUERY_TIMEOUT_S = 10.0
PREVIEW_ROWS = 25                # rows of the result the model sees to write the answer

# ---------- providers
DEFAULT_PROVIDER = "groq"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_DEFAULT_MODEL = "openai/gpt-oss-120b"
OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_DEFAULT_MODEL = "llama3.1:8b"

# USD per 1M tokens (input, output), from console.groq.com/docs/models in December 2026.
# Used only for the cost estimate of the evaluation; check the console for current prices.
PRICES = {
    "openai/gpt-oss-120b": (0.33, 0.71),
    "openai/gpt-oss-20b": (0.17, 0.36),
}


def secret(name: str) -> str | None:
    """An environment variable, else a Streamlit secret, else None."""
    value = os.environ.get(name)
    if value:
        return value
    try:
        import streamlit as st

        return st.secrets.get(name) or None
    except Exception:  # no Streamlit, no secrets file, or not in a Streamlit run
        return None


def max_questions() -> int:
    """Questions a hosted session may ask the model (cached and example answers are free)."""
    try:
        return max(1, int(secret("RA_MAX_QUESTIONS") or MAX_QUESTIONS_PER_SESSION))
    except ValueError:
        return MAX_QUESTIONS_PER_SESSION


def provider() -> str:
    return (secret("RA_LLM_PROVIDER") or DEFAULT_PROVIDER).lower()


def groq_model() -> str:
    return secret("GROQ_MODEL") or GROQ_DEFAULT_MODEL


def ollama_model() -> str:
    return secret("OLLAMA_MODEL") or OLLAMA_DEFAULT_MODEL


def cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float | None:
    price = PRICES.get(model)
    if price is None:
        return None
    return (prompt_tokens * price[0] + completion_tokens * price[1]) / 1e6
