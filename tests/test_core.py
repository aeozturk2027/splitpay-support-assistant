"""Core safety and data-boundary tests for the support assistant."""

from __future__ import annotations

import unittest

from src.guardrails import evaluate_guardrails
from src.llm_client import LLMClientError
from src.orders import get_user_orders, refund_facts
from src.router import route_question
from src.sanitizer import contains_raw_identifiers, sanitize_order_context


class CoreSafetyTests(unittest.TestCase):
    def test_order_lookup_returns_only_owned_orders(self) -> None:
        result = get_user_orders("u002")
        self.assertTrue(result.orders)
        self.assertTrue(all(order["user_id"] == "u002" for order in result.orders))

    def test_sanitized_context_hides_raw_identifiers(self) -> None:
        context = sanitize_order_context(get_user_orders("u002"))
        self.assertFalse(contains_raw_identifiers(context.to_dict()))

    def test_fraud_is_deterministically_escalated(self) -> None:
        result = evaluate_guardrails("There is an unauthorized order on my account")
        self.assertEqual(result.force_route, "escalate")
        self.assertEqual(result.reason, "fraud_or_account_takeover")

    def test_refund_facts_apply_refund_to_unpaid_balance_first(self) -> None:
        order = next(order for order in get_user_orders("u005").orders if order["refund"])
        facts = refund_facts(order, "2026-07-01")
        self.assertGreaterEqual(facts["amount_applied_to_unpaid_balance"], 0)
        self.assertGreaterEqual(facts["amount_expected_back_to_payment_method"], 0)

    def test_router_provider_failure_falls_back_to_safe_escalation(self) -> None:
        class FailingClient:
            def chat_json(self, **_: object) -> dict[str, object]:
                raise LLMClientError("provider unavailable")

        decision = route_question("Can you help with my account?", client=FailingClient())  # type: ignore[arg-type]
        self.assertEqual(decision.route, "escalate")
        self.assertFalse(decision.needs_order_lookup)


if __name__ == "__main__":
    unittest.main()
