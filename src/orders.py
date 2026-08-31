"""Order data loading and authorized user-specific lookup helpers."""

from __future__ import annotations

import json
from copy import deepcopy
from datetime import date, timedelta
from functools import lru_cache
from typing import Any

from src.config import ORDERS_PATH
from src.schemas import OrderLookupResult


@lru_cache(maxsize=1)
def load_order_data() -> dict[str, Any]:
    """Load the synthetic orders fixture."""
    with ORDERS_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def today() -> str:
    return str(load_order_data()["today"])


def users() -> list[dict[str, Any]]:
    return deepcopy(load_order_data().get("users", []))


def orders() -> list[dict[str, Any]]:
    return deepcopy(load_order_data().get("orders", []))


def get_user(user_id: str) -> dict[str, Any] | None:
    """Return a user by id from the synthetic fixture."""
    for user in load_order_data().get("users", []):
        if user.get("user_id") == user_id:
            return deepcopy(user)
    return None


def get_user_orders(user_id: str) -> OrderLookupResult:
    """Return only orders owned by the provided user_id."""
    owned = [
        deepcopy(order)
        for order in load_order_data().get("orders", [])
        if order.get("user_id") == user_id
    ]
    return OrderLookupResult(today=today(), user_id=user_id, orders=owned)


def merchant_names_for_user(user_id: str) -> list[str]:
    """Return unique merchant names from a user's own orders."""
    seen: set[str] = set()
    names: list[str] = []
    for order in get_user_orders(user_id).orders:
        merchant = str(order.get("merchant", "")).strip()
        if merchant and merchant not in seen:
            seen.add(merchant)
            names.append(merchant)
    return names


def find_user_orders(
    user_id: str,
    *,
    merchant_hint: str | None = None,
    status: str | None = None,
) -> OrderLookupResult:
    """Find authorized orders by optional merchant substring and status."""
    result = get_user_orders(user_id)
    filtered = result.orders
    if merchant_hint:
        hint = merchant_hint.lower()
        filtered = [
            order for order in filtered if hint in str(order.get("merchant", "")).lower()
        ]
    if status:
        filtered = [order for order in filtered if order.get("status") == status]
    return OrderLookupResult(today=result.today, user_id=user_id, orders=filtered)


def next_installment(order: dict[str, Any]) -> dict[str, Any] | None:
    """Return the next upcoming or failed installment by due date."""
    installments = [
        installment
        for installment in order.get("installments", [])
        if installment.get("status") in {"upcoming", "failed", "paused"}
    ]
    installments.sort(key=lambda item: str(item.get("due_date", "")))
    return deepcopy(installments[0]) if installments else None


def failed_installments(order: dict[str, Any]) -> list[dict[str, Any]]:
    """Return failed installments for an order."""
    return [
        deepcopy(installment)
        for installment in order.get("installments", [])
        if installment.get("status") == "failed"
    ]


def upcoming_installments(order: dict[str, Any]) -> list[dict[str, Any]]:
    """Return upcoming installments for an order."""
    return [
        deepcopy(installment)
        for installment in order.get("installments", [])
        if installment.get("status") == "upcoming"
    ]


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def _round_money(value: float) -> float:
    return round(value + 0.0000001, 2)


def _business_days_between(start: date, end: date) -> int:
    """Count weekdays after start through end."""
    if end <= start:
        return 0
    count = 0
    current = start + timedelta(days=1)
    while current <= end:
        if current.weekday() < 5:
            count += 1
        current += timedelta(days=1)
    return count


def unpaid_installments(order: dict[str, Any]) -> list[dict[str, Any]]:
    """Return installments that are not paid yet."""
    return [
        deepcopy(installment)
        for installment in order.get("installments", [])
        if installment.get("status") in {"upcoming", "failed", "paused"}
    ]


def unpaid_balance(order: dict[str, Any]) -> float:
    """Return the current unpaid balance from non-paid installments."""
    return _round_money(
        sum(float(installment.get("amount") or 0) for installment in unpaid_installments(order))
    )


def next_payment_facts(order: dict[str, Any]) -> dict[str, Any]:
    """Facts for next-payment questions."""
    installment = next_installment(order)
    return {
        "has_next_payment": installment is not None,
        "next_installment": installment,
    }


def reschedule_facts(order: dict[str, Any], today_value: str) -> dict[str, Any]:
    """Facts for payment rescheduling eligibility."""
    current_date = _parse_date(today_value)
    upcoming = upcoming_installments(order)
    upcoming.sort(key=lambda item: str(item.get("due_date", "")))
    target = upcoming[0] if upcoming else None
    due_date = _parse_date(str(target.get("due_date"))) if target else None
    days_until_due = (due_date - current_date).days if current_date and due_date else None
    used = int(order.get("reschedules_used") or 0)
    can_request = bool(target and used < 3 and days_until_due is not None and days_until_due >= 1)
    return {
        "reschedules_used": used,
        "max_reschedules_per_order": 3,
        "first_reschedule_is_free": used == 0,
        "subsequent_reschedule_fee": 5,
        "max_push_days": 14,
        "requires_at_least_24_hours_before_due": True,
        "target_installment": deepcopy(target),
        "days_until_due": days_until_due,
        "can_request_reschedule_based_on_order_state": can_request,
        "cannot_reschedule_failed_installments": bool(failed_installments(order)),
    }


def failed_payment_facts(order: dict[str, Any]) -> dict[str, Any]:
    """Facts for failed-payment questions."""
    failed = failed_installments(order)
    return {
        "has_failed_installment": bool(failed),
        "failed_installments": failed,
        "failed_installments_must_be_repaid_not_rescheduled": bool(failed),
        "automatic_retry_after_hours": 48,
        "failed_payment_fee_after_second_failed_attempt": 10,
    }


def refund_facts(order: dict[str, Any], today_value: str) -> dict[str, Any]:
    """Facts for refund and return questions."""
    refund = deepcopy(order.get("refund"))
    balance = unpaid_balance(order)
    refund_amount = float((refund or {}).get("amount") or 0)
    current_date = _parse_date(today_value)
    issued_date = _parse_date(str((refund or {}).get("issued_date"))) if refund else None
    business_days_elapsed = (
        _business_days_between(issued_date, current_date)
        if issued_date and current_date
        else None
    )
    amount_to_unpaid_balance = min(refund_amount, balance)
    amount_to_payment_method = max(refund_amount - balance, 0)
    return {
        "has_refund": refund is not None,
        "refund": refund,
        "unpaid_balance": balance,
        "remaining_unpaid_installments_count": len(unpaid_installments(order)),
        "refund_applies_to_remaining_unpaid_installments_first": True,
        "amount_applied_to_unpaid_balance": _round_money(amount_to_unpaid_balance),
        "amount_expected_back_to_payment_method": _round_money(amount_to_payment_method),
        "payment_method_refund_window": "3-10 business days",
        "business_days_since_refund_issued": business_days_elapsed,
        "inside_standard_refund_window": (
            business_days_elapsed is not None and business_days_elapsed <= 10
        ),
    }


def dispute_facts(order: dict[str, Any], today_value: str) -> dict[str, Any]:
    """Facts for item-not-received or not-as-described dispute questions."""
    current_date = _parse_date(today_value)
    order_date = _parse_date(str(order.get("order_date")))
    days_since_order = (current_date - order_date).days if current_date and order_date else None
    return {
        "days_since_order": days_since_order,
        "within_90_day_dispute_window": days_since_order is not None and days_since_order <= 90,
        "must_contact_merchant_first": True,
        "merchant_response_wait_days": 15,
        "upcoming_installments_pause_during_investigation": True,
        "opening_updating_or_ruling_on_dispute_requires_human_agent": True,
    }


def build_order_facts(
    order: dict[str, Any],
    *,
    today_value: str,
    fact_kinds: list[str],
) -> dict[str, Any]:
    """Build deterministic facts so the LLM does not do account-state arithmetic."""
    builders = {
        "next_payment": lambda: next_payment_facts(order),
        "reschedule": lambda: reschedule_facts(order, today_value),
        "failed_payment": lambda: failed_payment_facts(order),
        "refund": lambda: refund_facts(order, today_value),
        "dispute": lambda: dispute_facts(order, today_value),
    }
    facts: dict[str, Any] = {}
    for kind in fact_kinds:
        builder = builders.get(kind)
        if builder:
            facts[kind] = builder()
    return facts
