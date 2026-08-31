# Decision 1: Retrieval and routing
Decision: Use lightweight lexical/BM25-style policy candidates plus an LLM router, not embeddings.
Options: pure LLM routing, embeddings/hybrid retrieval, lexical candidates plus router.
Why: The corpus is only 12 short policy files; lexical candidates reduce hidden-case misses without adding embedding cost or infrastructure.
What would change my mind: A larger or frequently changing policy corpus with repeated context-selection failures.

# Decision 2: Guardrails and deterministic tools
Decision: Run deterministic guardrails before the router, and keep account math in tool code.
Options: ask the LLM to decide everything, add a third guardrail LLM, or use deterministic prechecks/tools.
Why: Fraud, hardship, exact limits, dispute actions, and payment/refund math are too sensitive or precise to leave to generation.
What would change my mind: Strong measured evidence that deterministic rules block valid support cases more often than they prevent unsafe answers.

# Decision 3: Privacy and observability
Decision: Send the answer LLM only policy text and sanitized order facts, and log LLM calls to local JSONL.
Options: send raw order records, skip logging, use a database/tracing stack, or log local JSONL.
Why: Raw user/order IDs are unnecessary for wording; JSONL gives useful local latency, token, and cost visibility without extra infrastructure.
What would change my mind: A production deployment, where I would use centralized tracing, retention controls, and provider billing reconciliation.
