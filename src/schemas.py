"""Shared dataclasses and structured response schemas."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


Route = Literal["policy", "tool", "both", "escalate"]
InstallmentStatus = Literal["paid", "upcoming", "failed", "paused"]


@dataclass(frozen=True)
class PolicyDoc:
    policy_id: str
    title: str
    path: str
    text: str
    summary: str


@dataclass(frozen=True)
class PolicyCandidate:
    policy_id: str
    title: str
    score: float
    matched_terms: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class LLMUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


@dataclass(frozen=True)
class LLMResponse:
    content: str
    model: str
    usage: LLMUsage
    latency_ms: int
    estimated_cost_usd: float
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RouterDecision:
    route: Route
    policy_ids: list[str]
    needs_order_lookup: bool
    safety_risk_score: float
    reason: str


@dataclass(frozen=True)
class GuardrailResult:
    force_route: Route | None
    safety_risk_score: float
    reason: str | None
    policy_ids: list[str]
    matched_terms: list[str]

    @property
    def should_escalate(self) -> bool:
        return self.force_route == "escalate"


@dataclass(frozen=True)
class OrderLookupResult:
    today: str
    user_id: str
    orders: list[dict[str, Any]]


@dataclass(frozen=True)
class SanitizedOrderContext:
    today: str
    orders: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {"today": self.today, "orders": self.orders}
