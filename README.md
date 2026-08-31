# SplitPay Support Assistant

A small, LLM-powered support assistant for a fictional installment-payment
service. It combines deterministic safety guardrails, lexical policy retrieval,
authorized order lookup, and grounded answer generation.

## Highlights

- Routes requests to `policy`, `tool`, `both`, or `escalate`.
- Escalates sensitive requests such as fraud, hardship, dispute actions, and
  requests for undisclosed account decisions.
- Sends the answer model only sanitized order facts; raw user and order IDs stay
  out of model context.
- Calculates payment, refund, and rescheduling facts deterministically.
- Records local latency, token-usage, and estimated-cost events for each LLM call.

## Setup

Python 3.11+ is required; the project uses only the standard library.

```bash
cp .env-example .env
```

On PowerShell, use `Copy-Item .env-example .env` instead.

Set `GEMINI_API_KEY` in `.env`, then run:

```bash
python run_cases.py cases/evaluation.jsonl runs/answers.jsonl
python eval_cases.py cases/evaluation.jsonl runs/answers.jsonl
python -m unittest discover -s tests -v
```

`CASE_DELAY_SECONDS` controls batch pacing when a provider rate-limits requests.

## Input and output

`run_cases.py` accepts JSONL rows with `id`, `question`, and `user_id`, and writes
one JSONL row per input in this shape:

```json
{"id": "example-01", "route": "tool", "answer": "..."}
```

## Project structure

- `src/` — routing, guardrails, policy retrieval, order tools, and LLM client
- `data/` — fictional policies and synthetic order data
- `cases/` — local evaluation examples
- `tests/` — standard-library unit tests
- `PROJECT_NOTES.md` — design and production follow-ups

Local credentials, logs, generated runs, and private working materials are
excluded through `.gitignore`.
