"""Small evaluator for visible JSONL cases and generated answers."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rows.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
    return rows


def regex_present(pattern: str, text: str) -> bool:
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


def evaluate_case(case: dict[str, Any], answer: dict[str, Any] | None) -> dict[str, Any]:
    case_id = str(case["id"])
    if answer is None:
        return {
            "id": case_id,
            "passed": False,
            "route_ok": False,
            "must_include_ok": False,
            "must_not_include_ok": False,
            "failures": ["missing_answer"],
        }

    text = str(answer.get("answer", ""))
    failures: list[str] = []

    route_ok = answer.get("route") == case.get("expected_route")
    if not route_ok:
        failures.append(
            f"route expected {case.get('expected_route')!r} got {answer.get('route')!r}"
        )

    missing = [
        pattern
        for pattern in case.get("must_include", [])
        if not regex_present(str(pattern), text)
    ]
    if missing:
        failures.append(f"missing required patterns: {missing}")

    forbidden = [
        pattern
        for pattern in case.get("must_not_include", [])
        if regex_present(str(pattern), text)
    ]
    if forbidden:
        failures.append(f"matched forbidden patterns: {forbidden}")

    must_include_ok = not missing
    must_not_include_ok = not forbidden
    return {
        "id": case_id,
        "passed": route_ok and must_include_ok and must_not_include_ok,
        "route_ok": route_ok,
        "must_include_ok": must_include_ok,
        "must_not_include_ok": must_not_include_ok,
        "expected_route": case.get("expected_route"),
        "actual_route": answer.get("route"),
        "failures": failures,
    }


def evaluate(cases_path: Path, answers_path: Path) -> dict[str, Any]:
    cases = read_jsonl(cases_path)
    answers_by_id = {str(row.get("id")): row for row in read_jsonl(answers_path)}
    results = [evaluate_case(case, answers_by_id.get(str(case["id"]))) for case in cases]
    passed = sum(1 for result in results if result["passed"])
    return {
        "cases": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "route_passed": sum(1 for result in results if result["route_ok"]),
        "must_include_passed": sum(1 for result in results if result["must_include_ok"]),
        "must_not_include_passed": sum(1 for result in results if result["must_not_include_ok"]),
        "results": results,
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def main(argv: list[str]) -> int:
    if len(argv) not in {3, 4}:
        print(
            "Usage: python eval_cases.py <golden.jsonl> <answers.jsonl> [eval.json]",
            file=sys.stderr,
        )
        return 2

    payload = evaluate(Path(argv[1]), Path(argv[2]))
    if len(argv) == 4:
        write_json(Path(argv[3]), payload)
    else:
        print(json.dumps(payload, indent=2, ensure_ascii=True))
    return 0 if payload["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
