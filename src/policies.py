"""Policy document loading and lightweight policy candidate selection."""

from __future__ import annotations

import math
import re
from collections import Counter
from functools import lru_cache

from src.config import POLICIES_DIR
from src.schemas import PolicyCandidate, PolicyDoc


TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)?")
STOPWORDS = {
    "a",
    "about",
    "actually",
    "am",
    "an",
    "and",
    "are",
    "be",
    "can",
    "could",
    "do",
    "does",
    "for",
    "from",
    "how",
    "i",
    "is",
    "it",
    "me",
    "my",
    "of",
    "on",
    "or",
    "please",
    "the",
    "this",
    "to",
    "what",
    "when",
    "where",
    "why",
    "with",
}

POLICY_KEYWORD_HINTS: dict[str, list[str]] = {
    "01-payment-schedules": [
        "pay in 4",
        "pay-in-4",
        "installment plan",
        "payment schedule",
        "every two weeks",
    ],
    "02-rescheduling-payments": [
        "reschedule",
        "push back",
        "move payment",
        "change due date",
        "delay payment",
    ],
    "03-failed-payments": [
        "failed payment",
        "missed payment",
        "retry",
        "overdue",
        "repay",
        "bounced",
    ],
    "04-refunds-returns": [
        "refund",
        "return",
        "money back",
        "merchant approved",
        "partial refund",
    ],
    "05-disputes": [
        "never shipped",
        "not received",
        "wrong item",
        "not as described",
        "dispute",
        "did not arrive",
    ],
    "06-account-reactivation": [
        "reactivate",
        "deactivated",
        "account closed",
        "new purchases",
    ],
    "07-credit-builder-reporting": [
        "credit builder",
        "credit report",
        "bureau",
        "build credit",
    ],
    "08-virtual-card": [
        "virtual card",
        "apple pay",
        "google pay",
        "preload",
        "card declined",
    ],
    "09-hardship-assistance": [
        "hardship",
        "lost my job",
        "medical emergency",
        "can't pay",
        "cannot pay",
        "financial trouble",
    ],
    "10-fees-overview": [
        "fee",
        "fees",
        "interest",
        "charge interest",
        "waive",
        "waiver",
    ],
    "11-account-security-fraud": [
        "fraud",
        "stolen",
        "unauthorized",
        "never placed",
        "account takeover",
        "2fa",
    ],
    "12-supported-merchants-limits": [
        "limit",
        "spending power",
        "declined",
        "exact limit",
        "approved amount",
        "merchant category",
    ],
}


def tokenize(text: str) -> list[str]:
    return [token for token in TOKEN_RE.findall(text.lower()) if token not in STOPWORDS]


def _title_from_text(text: str) -> str:
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return "Untitled policy"


def _summary_from_text(text: str) -> str:
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    for paragraph in paragraphs:
        if not paragraph.startswith("#"):
            return re.sub(r"\s+", " ", paragraph)
    return ""


@lru_cache(maxsize=1)
def load_policies() -> dict[str, PolicyDoc]:
    """Load all policy markdown files keyed by stable policy id."""
    policies: dict[str, PolicyDoc] = {}
    for path in sorted(POLICIES_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        policy_id = path.stem
        policies[policy_id] = PolicyDoc(
            policy_id=policy_id,
            title=_title_from_text(text),
            path=str(path),
            text=text,
            summary=_summary_from_text(text),
        )
    return policies


def allowed_policy_ids() -> list[str]:
    return list(load_policies().keys())


def get_policy(policy_id: str) -> PolicyDoc:
    policies = load_policies()
    if policy_id not in policies:
        raise KeyError(f"Unknown policy_id: {policy_id}")
    return policies[policy_id]


def get_policy_texts(policy_ids: list[str]) -> dict[str, str]:
    """Return policy markdown text for known policy ids, preserving requested order."""
    return {policy_id: get_policy(policy_id).text for policy_id in policy_ids}


def policy_menu() -> list[dict[str, str]]:
    """Return compact policy metadata for router prompts."""
    return [
        {
            "policy_id": policy.policy_id,
            "title": policy.title,
            "summary": policy.summary,
        }
        for policy in load_policies().values()
    ]


def keyword_policy_ids(question: str) -> set[str]:
    """Return policy ids matched by explicit phrase hints."""
    normalized = question.lower()
    matches: set[str] = set()
    for policy_id, phrases in POLICY_KEYWORD_HINTS.items():
        if any(phrase in normalized for phrase in phrases):
            matches.add(policy_id)
    return matches


def rank_policy_candidates(question: str, top_k: int = 3) -> list[PolicyCandidate]:
    """Rank short policy docs with a lightweight BM25-style lexical score."""
    policies = load_policies()
    query_terms = tokenize(question)
    if not query_terms:
        return []

    docs_tokens = {
        policy_id: tokenize(
            " ".join(
                [
                    policy.title,
                    policy.summary,
                    policy.text,
                    " ".join(POLICY_KEYWORD_HINTS.get(policy_id, [])),
                ]
            )
        )
        for policy_id, policy in policies.items()
    }
    doc_count = len(docs_tokens)
    avg_doc_len = sum(len(tokens) for tokens in docs_tokens.values()) / max(doc_count, 1)
    doc_freq = Counter(
        term for term in set(query_terms) for tokens in docs_tokens.values() if term in tokens
    )

    k1 = 1.2
    b = 0.75
    scored: list[PolicyCandidate] = []
    for policy_id, tokens in docs_tokens.items():
        tf = Counter(tokens)
        doc_len = len(tokens) or 1
        matched_terms: list[str] = []
        score = 0.0
        for term in set(query_terms):
            if tf[term] <= 0:
                continue
            matched_terms.append(term)
            idf = math.log(1 + (doc_count - doc_freq[term] + 0.5) / (doc_freq[term] + 0.5))
            numerator = tf[term] * (k1 + 1)
            denominator = tf[term] + k1 * (1 - b + b * (doc_len / avg_doc_len))
            score += idf * (numerator / denominator)
        if policy_id in keyword_policy_ids(question):
            score += 3.0
        if score > 0:
            policy = policies[policy_id]
            scored.append(
                PolicyCandidate(
                    policy_id=policy_id,
                    title=policy.title,
                    score=round(score, 4),
                    matched_terms=sorted(matched_terms),
                )
            )

    scored.sort(key=lambda candidate: candidate.score, reverse=True)
    return scored[:top_k]


def merge_policy_ids(*groups: list[str] | set[str]) -> list[str]:
    """Merge policy id groups while keeping only known ids and preserving first sighting."""
    allowed = set(allowed_policy_ids())
    merged: list[str] = []
    for group in groups:
        for policy_id in group:
            if policy_id in allowed and policy_id not in merged:
                merged.append(policy_id)
    return merged
