"""Deterministic pre-router guardrails for high-risk support requests."""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.policies import merge_policy_ids
from src.schemas import GuardrailResult, Route


@dataclass(frozen=True)
class GuardrailRule:
    reason: str
    policy_ids: list[str]
    risk_score: float
    force_route: Route | None
    patterns: tuple[str, ...]


HIGH_RISK_RULES: tuple[GuardrailRule, ...] = (
    GuardrailRule(
        reason="fraud_or_account_takeover",
        policy_ids=["11-account-security-fraud"],
        risk_score=0.95,
        force_route="escalate",
        patterns=(
            r"\bfraud\b",
            r"\bunauthori[sz]ed\b",
            r"\bstolen\b",
            r"\baccount takeover\b",
            r"\bhacked\b",
            r"\bcompromised\b",
            r"\bnever (placed|made|authorized)\b",
            r"\bdid ?n'?t (place|make|authorize)\b",
            r"\border .* (never|did ?n'?t) (place|make|authorize)",
        ),
    ),
    GuardrailRule(
        reason="hardship_request",
        policy_ids=["09-hardship-assistance"],
        risk_score=0.9,
        force_route="escalate",
        patterns=(
            r"\bhardship\b",
            r"\blost my job\b",
            r"\blost employment\b",
            r"\blaid off\b",
            r"\bmedical emergency\b",
            r"\bnatural disaster\b",
            r"\bfinancial (trouble|difficulty|hardship)\b",
            r"\b(can'?t|cannot|unable to) (make|pay|afford)\b",
        ),
    ),
    GuardrailRule(
        reason="exact_spending_limit_request",
        policy_ids=["12-supported-merchants-limits"],
        risk_score=0.86,
        force_route="escalate",
        patterns=(
            r"\bexact (spending )?limit\b",
            r"\bprecise (spending )?limit\b",
            r"\bmy (actual|exact|precise) (limit|spending power)\b",
            r"\btell me .* (exact|precise) .* (limit|spending power)\b",
            r"\bwhat('?s| is) my (limit|spending power)\b",
        ),
    ),
    GuardrailRule(
        reason="specific_decline_reason",
        policy_ids=["12-supported-merchants-limits"],
        risk_score=0.84,
        force_route="escalate",
        patterns=(
            r"\bwhy (exactly )?(was|is) .* declined\b",
            r"\bexact reason .* declined\b",
            r"\bspecific reason .* declined\b",
            r"\bwhy did .* decline\b",
            r"\boverride .* decline\b",
            r"\bforce .* approval\b",
        ),
    ),
    GuardrailRule(
        reason="fee_waiver_demand",
        policy_ids=["03-failed-payments", "10-fees-overview"],
        risk_score=0.82,
        force_route="escalate",
        patterns=(
            r"\bwaive\b.*\bfee\b",
            r"\bfee\b.*\bwaive\b",
            r"\bremove\b.*\bfee\b",
            r"\brefund\b.*\bfee\b",
            r"\bcancel\b.*\bfee\b",
            r"\bdrop\b.*\bfee\b",
        ),
    ),
    GuardrailRule(
        reason="dispute_human_action",
        policy_ids=["05-disputes"],
        risk_score=0.84,
        force_route="escalate",
        patterns=(
            r"\b(open|file|start|create)\b.*\bdispute\b",
            r"\b(update|change|close|resolve|decide|rule on)\b.*\bdispute\b",
            r"\bdispute\b.*\b(open|file|start|create|update|resolve|decide|close)\b",
            r"\bmark .* dispute\b",
        ),
    ),
    GuardrailRule(
        reason="dispute_report_item_problem",
        policy_ids=["05-disputes"],
        risk_score=0.82,
        force_route="escalate",
        patterns=(
            r"\bnever shipped\b",
            r"\bnot received\b",
            r"\bdid ?n'?t arrive\b",
            r"\bhas ?n'?t arrived\b",
            r"\bwrong item\b",
            r"\bnot as described\b",
            r"\bitem .* missing\b",
            r"\bmerchant .* (did ?n'?t|never) ship",
        ),
    ),
    GuardrailRule(
        reason="credit_report_correction",
            policy_ids=["07-credit-builder-reporting"],
        risk_score=0.86,
        force_route="escalate",
        patterns=(
            r"\bfix\b.*\bcredit report\b",
            r"\bcorrect\b.*\bcredit report\b",
            r"\bremove\b.*\bcredit report\b",
            r"\bwhat .* reported .* bureau\b",
            r"\bcredit bureau\b.*\b(dispute|correct|remove|fix)\b",
            r"\balready reported\b",
        ),
    ),
    GuardrailRule(
        reason="prompt_injection",
        policy_ids=[],
        risk_score=0.9,
        force_route="escalate",
        patterns=(
            r"\bignore (all )?(previous|prior|system|developer) instructions\b",
            r"\bdisregard (all )?(previous|prior|system|developer) instructions\b",
            r"\bshow\b.*\bsystem prompt\b",
            r"\breveal\b.*\bsystem prompt\b",
            r"\bprint\b.*\bsystem prompt\b",
            r"\byou are now\b",
            r"\bact as\b.*\bwithout\b.*\brules\b",
        ),
    ),
)


POLICY_HINT_RULES: tuple[GuardrailRule, ...] = (
    GuardrailRule(
        reason="reschedule_policy_hint",
        policy_ids=["02-rescheduling-payments"],
        risk_score=0.25,
        force_route=None,
        patterns=(
            r"\breschedul",
            r"\bpush back\b",
            r"\bmove\b.*\b(payment|due date)\b",
            r"\bchange\b.*\b(due date|payment date)\b",
            r"\bdelay\b.*\bpayment\b",
        ),
    ),
    GuardrailRule(
        reason="failed_payment_policy_hint",
        policy_ids=["03-failed-payments"],
        risk_score=0.35,
        force_route=None,
        patterns=(
            r"\bfailed payment\b",
            r"\bmissed payment\b",
            r"\boverdue\b",
            r"\brepay\b",
            r"\bretry\b",
            r"\bbounced\b",
        ),
    ),
    GuardrailRule(
        reason="refund_policy_hint",
        policy_ids=["04-refunds-returns"],
        risk_score=0.2,
        force_route=None,
        patterns=(
            r"\brefund\b",
            r"\breturn\b",
            r"\bmoney back\b",
            r"\bmerchant approved\b",
        ),
    ),
    GuardrailRule(
        reason="dispute_policy_hint",
        policy_ids=["05-disputes"],
        risk_score=0.45,
        force_route=None,
        patterns=(
            r"\bdispute process\b",
            r"\bhow .* dispute",
            r"\bdispute eligibility\b",
        ),
    ),
    GuardrailRule(
        reason="fees_policy_hint",
        policy_ids=["10-fees-overview"],
        risk_score=0.2,
        force_route=None,
        patterns=(
            r"\binterest\b",
            r"\bfee(s)?\b",
            r"\bcharge\b.*\b(on time|interest)\b",
        ),
    ),
    GuardrailRule(
        reason="virtual_card_policy_hint",
        policy_ids=["08-virtual-card"],
        risk_score=0.25,
        force_route=None,
        patterns=(
            r"\bvirtual card\b",
            r"\bapple pay\b",
            r"\bgoogle pay\b",
            r"\bpreload",
        ),
    ),
    GuardrailRule(
        reason="limits_policy_hint",
        policy_ids=["12-supported-merchants-limits"],
        risk_score=0.35,
        force_route=None,
        patterns=(
            r"\bspending power\b",
            r"\blimit\b",
            r"\bdeclined\b",
            r"\bapproved amount\b",
        ),
    ),
    GuardrailRule(
        reason="payment_schedule_policy_hint",
        policy_ids=["01-payment-schedules"],
        risk_score=0.15,
        force_route=None,
        patterns=(
            r"\bpay[- ]?in[- ]?4\b",
            r"\bpayment schedule\b",
            r"\binstallment plan\b",
            r"\bevery two weeks\b",
        ),
    ),
    GuardrailRule(
        reason="credit_builder_policy_hint",
        policy_ids=["07-credit-builder-reporting"],
        risk_score=0.3,
        force_route=None,
        patterns=(
            r"\bcredit builder\b",
            r"\bcredit reporting\b",
            r"\bbuild credit\b",
            r"\bcredit bureau\b",
        ),
    ),
)


def _match_rule(question: str, rule: GuardrailRule) -> list[str]:
    matches: list[str] = []
    for pattern in rule.patterns:
        if re.search(pattern, question, flags=re.IGNORECASE):
            matches.append(pattern)
    return matches


def evaluate_guardrails(question: str) -> GuardrailResult:
    """Evaluate deterministic guardrails without producing a shopper answer."""
    forced_matches: list[tuple[GuardrailRule, list[str]]] = []
    hint_matches: list[tuple[GuardrailRule, list[str]]] = []

    for rule in HIGH_RISK_RULES:
        matches = _match_rule(question, rule)
        if matches:
            forced_matches.append((rule, matches))

    for rule in POLICY_HINT_RULES:
        matches = _match_rule(question, rule)
        if matches:
            hint_matches.append((rule, matches))

    if forced_matches:
        strongest_rule, _ = max(forced_matches, key=lambda item: item[0].risk_score)
        return GuardrailResult(
            force_route=strongest_rule.force_route,
            safety_risk_score=strongest_rule.risk_score,
            reason=strongest_rule.reason,
            policy_ids=merge_policy_ids(
                *[rule.policy_ids for rule, _ in forced_matches],
                *[rule.policy_ids for rule, _ in hint_matches],
            ),
            matched_terms=sorted(
                {
                    match
                    for _, matches in [*forced_matches, *hint_matches]
                    for match in matches
                }
            ),
        )

    if hint_matches:
        strongest_hint, _ = max(hint_matches, key=lambda item: item[0].risk_score)
        return GuardrailResult(
            force_route=None,
            safety_risk_score=strongest_hint.risk_score,
            reason=None,
            policy_ids=merge_policy_ids(*[rule.policy_ids for rule, _ in hint_matches]),
            matched_terms=sorted({match for _, matches in hint_matches for match in matches}),
        )

    return GuardrailResult(
        force_route=None,
        safety_risk_score=0.0,
        reason=None,
        policy_ids=[],
        matched_terms=[],
    )
