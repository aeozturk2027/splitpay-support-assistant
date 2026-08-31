# Project Notes

## Design

The assistant combines deterministic safety checks, lexical policy retrieval, and
an LLM router. Order data is looked up only for the requested user and is
sanitized before it reaches the answer model. Financial facts are calculated in
code rather than delegated to the model.

## Evaluation

`cases/evaluation.jsonl` contains synthetic examples for local evaluation. The
unit tests cover authorization boundaries, identifier sanitization, financial
fact calculation, and high-risk routing rules.

## Production follow-ups

For a production deployment, add provider-level retry telemetry, centralized
tracing with retention controls, authenticated identity binding, and broader
adversarial evaluation coverage.
