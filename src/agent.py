"""Top-level orchestration for guardrails, routing, lookups, and answering."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from src.answerer import generate_answer
from src.llm_client import LLMClient
from src.orders import find_user_orders, get_user_orders, merchant_names_for_user
from src.policies import get_policy_texts, merge_policy_ids
from src.router import route_question
from src.sanitizer import sanitize_order_context
from src.schemas import RouterDecision, SanitizedOrderContext


class AgentError(RuntimeError):
    """Raised when the agent cannot produce the required output contract."""


def match_merchant_hint(question: str, merchant_names: list[str]) -> str | None:
    """Find a user's merchant name mentioned in the question."""
    normalized = question.lower()
    matches = [
        merchant
        for merchant in merchant_names
        if merchant.lower() in normalized
    ]
    if not matches:
        return None
    matches.sort(key=len, reverse=True)
    return matches[0]


def fact_kinds_for_decision(decision: RouterDecision) -> list[str]:
    """Choose deterministic order facts from route and selected policies."""
    kinds: list[str] = []
    if decision.route in {"tool", "both"}:
        kinds.append("next_payment")

    policy_to_fact = {
        "02-rescheduling-payments": "reschedule",
        "03-failed-payments": "failed_payment",
        "04-refunds-returns": "refund",
        "05-disputes": "dispute",
    }
    for policy_id in decision.policy_ids:
        kind = policy_to_fact.get(policy_id)
        if kind and kind not in kinds:
            kinds.append(kind)
    return kinds


def _prepare_order_context(
    *,
    user_id: str,
    question: str,
    decision: RouterDecision,
    merchant_names: list[str],
) -> SanitizedOrderContext | None:
    if not decision.needs_order_lookup:
        return None

    merchant_hint = match_merchant_hint(question, merchant_names)
    lookup_result = (
        find_user_orders(user_id, merchant_hint=merchant_hint)
        if merchant_hint
        else get_user_orders(user_id)
    )
    return sanitize_order_context(
        lookup_result,
        fact_kinds=fact_kinds_for_decision(decision),
    )


def _prepare_policy_texts(decision: RouterDecision) -> dict[str, str]:
    policy_ids = merge_policy_ids(decision.policy_ids)
    return get_policy_texts(policy_ids) if policy_ids else {}


def answer_question(
    *,
    question: str,
    user_id: str,
    case_id: str | None = None,
    client: LLMClient | None = None,
) -> dict[str, Any]:
    """Answer one shopper question and return the run_cases contract shape."""
    merchant_names = merchant_names_for_user(user_id)
    llm_client = client or LLMClient()

    decision = route_question(
        question,
        merchant_names=merchant_names,
        client=llm_client,
        case_id=case_id,
    )
    policy_texts = _prepare_policy_texts(decision)
    order_context = _prepare_order_context(
        user_id=user_id,
        question=question,
        decision=decision,
        merchant_names=merchant_names,
    )
    answer = generate_answer(
        question=question,
        decision=decision,
        policy_texts=policy_texts,
        order_context=order_context,
        client=llm_client,
        case_id=case_id,
    )

    return {
        "route": decision.route,
        "answer": answer,
    }


def answer_question_debug(
    *,
    question: str,
    user_id: str,
    case_id: str | None = None,
    client: LLMClient | None = None,
) -> dict[str, Any]:
    """Debug variant that includes routing/context metadata for development only."""
    merchant_names = merchant_names_for_user(user_id)
    llm_client = client or LLMClient()
    decision = route_question(
        question,
        merchant_names=merchant_names,
        client=llm_client,
        case_id=case_id,
    )
    policy_texts = _prepare_policy_texts(decision)
    order_context = _prepare_order_context(
        user_id=user_id,
        question=question,
        decision=decision,
        merchant_names=merchant_names,
    )
    answer = generate_answer(
        question=question,
        decision=decision,
        policy_texts=policy_texts,
        order_context=order_context,
        client=llm_client,
        case_id=case_id,
    )
    return {
        "route": decision.route,
        "answer": answer,
        "debug": {
            "decision": asdict(decision),
            "matched_merchant": match_merchant_hint(question, merchant_names),
            "fact_kinds": fact_kinds_for_decision(decision),
            "policy_ids": list(policy_texts.keys()),
            "order_context": order_context.to_dict() if order_context else None,
        },
    }
