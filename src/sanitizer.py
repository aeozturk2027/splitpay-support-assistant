"""Sanitizes order facts before they are sent to the answer LLM."""

from __future__ import annotations

from typing import Any

from src.orders import build_order_facts, failed_installments, next_installment, upcoming_installments
from src.schemas import OrderLookupResult, SanitizedOrderContext


SENSITIVE_ORDER_KEYS = {"order_id", "user_id"}


def _strip_sensitive_keys(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _strip_sensitive_keys(item)
            for key, item in value.items()
            if key not in SENSITIVE_ORDER_KEYS
        }
    if isinstance(value, list):
        return [_strip_sensitive_keys(item) for item in value]
    return value


def sanitize_order(
    order: dict[str, Any],
    label: str,
    *,
    today_value: str | None = None,
    fact_kinds: list[str] | None = None,
) -> dict[str, Any]:
    """Return compact order facts without raw user_id or order_id."""
    sanitized = {
        "label": label,
        "merchant": order.get("merchant"),
        "order_date": order.get("order_date"),
        "total": order.get("total"),
        "plan": order.get("plan"),
        "status": order.get("status"),
        "reschedules_used": order.get("reschedules_used", 0),
        "refund": order.get("refund"),
        "next_installment": next_installment(order),
        "failed_installments": failed_installments(order),
        "upcoming_installments": upcoming_installments(order),
    }
    if today_value and fact_kinds:
        sanitized["facts"] = build_order_facts(
            order,
            today_value=today_value,
            fact_kinds=fact_kinds,
        )
    return _strip_sensitive_keys(sanitized)


def sanitize_order_context(
    result: OrderLookupResult,
    limit: int = 5,
    fact_kinds: list[str] | None = None,
) -> SanitizedOrderContext:
    """Sanitize authorized lookup results before sending them to an answer LLM."""
    orders = [
        sanitize_order(
            order,
            label=f"Order {chr(ord('A') + index)}",
            today_value=result.today,
            fact_kinds=fact_kinds,
        )
        for index, order in enumerate(result.orders[:limit])
    ]
    return SanitizedOrderContext(today=result.today, orders=orders)


def contains_raw_identifiers(context: dict[str, Any]) -> bool:
    """Best-effort assertion helper for tests and output validation."""
    def walk(value: Any) -> bool:
        if isinstance(value, dict):
            if any(key in SENSITIVE_ORDER_KEYS for key in value):
                return True
            return any(walk(item) for item in value.values())
        if isinstance(value, list):
            return any(walk(item) for item in value)
        if isinstance(value, str):
            return value.startswith("u") and value[1:].isdigit() or value.startswith("ord_")
        return False

    return walk(context)
