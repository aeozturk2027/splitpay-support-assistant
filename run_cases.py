"""Batch entrypoint for running the support agent over JSONL cases."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Iterable

from src.agent import answer_question
from src.config import case_delay_seconds, ensure_runtime_dirs


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                yield json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def run_cases(input_path: Path, output_path: Path) -> None:
    ensure_runtime_dirs()
    delay_seconds = case_delay_seconds()

    def rows() -> Iterable[dict[str, Any]]:
        for index, case in enumerate(read_jsonl(input_path)):
            if index > 0 and delay_seconds > 0:
                time.sleep(delay_seconds)
            case_id = str(case["id"])
            result = answer_question(
                question=str(case["question"]),
                user_id=str(case["user_id"]),
                case_id=case_id,
            )
            yield {
                "id": case_id,
                "route": result["route"],
                "answer": result["answer"],
            }

    write_jsonl(output_path, rows())


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("Usage: python run_cases.py <cases.jsonl> <answers.jsonl>", file=sys.stderr)
        return 2

    run_cases(Path(argv[1]), Path(argv[2]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
