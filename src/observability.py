"""Local JSONL logging for LLM calls and run diagnostics."""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import LLM_CALL_LOG_PATH, ensure_runtime_dirs
from src.schemas import LLMUsage


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_default(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    """Append one JSON object to a JSONL file."""
    ensure_runtime_dirs()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=True, default=_json_default) + "\n")


def log_llm_call(
    *,
    stage: str,
    model: str,
    latency_ms: int,
    usage: LLMUsage,
    estimated_cost_usd: float,
    success: bool,
    case_id: str | None = None,
    error: str | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    """Write a compact observability event for one LLM call."""
    record: dict[str, Any] = {
        "timestamp": utc_now_iso(),
        "case_id": case_id,
        "stage": stage,
        "model": model,
        "latency_ms": latency_ms,
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "total_tokens": usage.total_tokens,
        "estimated_cost_usd": estimated_cost_usd,
        "success": success,
    }
    if error:
        record["error"] = error
    if extra:
        record["extra"] = extra
    append_jsonl(LLM_CALL_LOG_PATH, record)
