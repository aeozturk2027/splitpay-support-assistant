"""Model pricing metadata used for approximate LLM cost calculations."""

from __future__ import annotations

from dataclasses import dataclass

from src.config import env
from src.schemas import LLMUsage


@dataclass(frozen=True)
class ModelPrice:
    input_per_1m: float
    output_per_1m: float


# Approximate defaults; production should source these from provider billing config.
MODEL_PRICING: dict[str, ModelPrice] = {
    "gpt-4o-mini": ModelPrice(input_per_1m=0.15, output_per_1m=0.60),
    "gpt-4.1-mini": ModelPrice(input_per_1m=0.40, output_per_1m=1.60),
    "gpt-4.1-nano": ModelPrice(input_per_1m=0.10, output_per_1m=0.40),
    # Gemini pricing changes over time; override via env for exact billing estimates.
    "gemini-3.1-flash-lite": ModelPrice(input_per_1m=0.10, output_per_1m=0.40),
    "gemini-3.5-flash": ModelPrice(input_per_1m=0.30, output_per_1m=2.50),
    "gemini-2.5-pro": ModelPrice(input_per_1m=1.25, output_per_1m=10.00),
    "gemini-3.1-pro-preview": ModelPrice(input_per_1m=2.00, output_per_1m=12.00),
}


def price_for_model(model: str) -> ModelPrice:
    """Return configured pricing for a model, with env overrides for experiments."""
    input_override = env("LLM_INPUT_PRICE_PER_1M")
    output_override = env("LLM_OUTPUT_PRICE_PER_1M")
    if input_override is not None and output_override is not None:
        return ModelPrice(float(input_override), float(output_override))
    return MODEL_PRICING.get(model, ModelPrice(input_per_1m=0.0, output_per_1m=0.0))


def estimate_cost_usd(model: str, usage: LLMUsage) -> float:
    """Estimate request cost from model pricing and token usage."""
    price = price_for_model(model)
    input_cost = (usage.input_tokens / 1_000_000) * price.input_per_1m
    output_cost = (usage.output_tokens / 1_000_000) * price.output_per_1m
    return round(input_cost + output_cost, 8)
