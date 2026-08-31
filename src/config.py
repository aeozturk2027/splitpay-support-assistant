"""Runtime configuration and project paths."""

from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
POLICIES_DIR = DATA_DIR / "policies"
ORDERS_PATH = DATA_DIR / "orders.json"
RUNS_DIR = PROJECT_ROOT / "runs"
LOGS_DIR = PROJECT_ROOT / "logs"
LLM_CALL_LOG_PATH = LOGS_DIR / "llm_calls.jsonl"


DEFAULT_ROUTER_MODEL = "gpt-4o-mini"
DEFAULT_ANSWER_MODEL = "gpt-4o-mini"
DEFAULT_LLM_API_BASE = "https://api.openai.com/v1/chat/completions"
DEFAULT_LLM_PROVIDER = "gemini"
DEFAULT_GEMINI_ROUTER_MODEL = "gemini-3.1-flash-lite"
DEFAULT_GEMINI_ANSWER_MODEL = "gemini-3.5-flash"
DEFAULT_GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"


def load_env_file(path: Path | None = None) -> None:
    """Load simple KEY=VALUE pairs from .env without adding a dependency."""
    env_path = path or PROJECT_ROOT / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


load_env_file()


def env(name: str, default: str | None = None) -> str | None:
    """Read an environment variable with an optional default."""
    value = os.getenv(name)
    return value if value not in (None, "") else default


def ensure_runtime_dirs() -> None:
    """Create local output directories used by runs and logging."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)


def llm_api_key() -> str | None:
    """Return the configured API key for the selected provider, if present."""
    if llm_provider() == "gemini":
        return gemini_api_key()
    return env("OPENAI_API_KEY") or env("LLM_API_KEY")


def llm_api_base() -> str:
    """Return the OpenAI-compatible chat completions endpoint."""
    return env("LLM_API_BASE", DEFAULT_LLM_API_BASE) or DEFAULT_LLM_API_BASE


def llm_provider() -> str:
    """Return the configured LLM provider."""
    return (env("LLM_PROVIDER", DEFAULT_LLM_PROVIDER) or DEFAULT_LLM_PROVIDER).lower()


def gemini_api_key() -> str | None:
    """Return the Gemini API key loaded from the environment or .env."""
    return env("GEMINI_API_KEY")


def gemini_api_base() -> str:
    """Return the Gemini REST API base URL."""
    return env("GEMINI_API_BASE", DEFAULT_GEMINI_API_BASE) or DEFAULT_GEMINI_API_BASE


def router_model() -> str:
    """Return the model used for routing."""
    default = DEFAULT_GEMINI_ROUTER_MODEL if llm_provider() == "gemini" else DEFAULT_ROUTER_MODEL
    return env("ROUTER_MODEL", default) or default


def answer_model() -> str:
    """Return the model used for shopper-facing answers."""
    default = DEFAULT_GEMINI_ANSWER_MODEL if llm_provider() == "gemini" else DEFAULT_ANSWER_MODEL
    return env("ANSWER_MODEL", default) or default


def case_delay_seconds() -> float:
    """Return delay between batch cases to avoid provider rate limits."""
    value = env("CASE_DELAY_SECONDS", "1")
    try:
        return max(float(value or 0), 0.0)
    except ValueError:
        return 1.0
