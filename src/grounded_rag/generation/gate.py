"""Abstention and clarification gate, run before any generation.

Checks run in this order, and the first that fires decides:

1. low evidence: no reranked passage reaches the calibrated threshold;
2. missing parameter: the best passage lists several values of a ``varies_by``
   dimension (plans, regions...) and the question names none of them;
3. unresolved conflict: active documents state different values for the answer.

Clarifying questions are built only from the user's own words and passages the user is
allowed to see, so an abstention never reveals that a restricted document exists.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from grounded_rag.models import Conflict, ScoredChunk
from grounded_rag.retrieval.conflicts import detect_conflicts, mentions
from grounded_rag.text import content_terms, content_tokens

GateReason = Literal["low_evidence", "missing_parameter", "conflict"]

# Outside this range the gate either never abstains on weak evidence or always abstains.
MIN_THRESHOLD, MAX_THRESHOLD = 0.05, 0.95


def validate_threshold(threshold: float) -> float:
    if not MIN_THRESHOLD <= threshold <= MAX_THRESHOLD:  # also rejects NaN
        raise ValueError(
            f"abstain threshold {threshold!r} must be in [{MIN_THRESHOLD}, {MAX_THRESHOLD}]"
        )
    return threshold


@dataclass(frozen=True)
class GateDecision:
    abstain: bool
    reason: GateReason | None = None
    clarifying_questions: list[str] = field(default_factory=list)
    context: list[ScoredChunk] = field(default_factory=list)
    conflicts: list[Conflict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _or_list(values: Sequence[str]) -> str:
    if len(values) <= 2:
        return " or ".join(values)
    return f"{', '.join(values[:-1])}, or {values[-1]}"


def _low_evidence_question(query: str, reranked: Sequence[ScoredChunk]) -> str:
    seen: set[str] = set()
    for hit in reranked:
        seen.update(content_tokens(hit.chunk.search_text))
    missing = [
        word for word in content_terms(query, stem=False) if not set(content_terms(word)) <= seen
    ]
    if missing:
        quoted = ", ".join(f"'{w}'" for w in missing)
        return (
            f"None of the documents you can access mention {quoted}. Can you rephrase, or say "
            "which product, policy or document this is about?"
        )
    if not content_terms(query):
        return "Could you rephrase with the specific topic, product, plan or error code you need?"
    return (
        "I found related documents, but none answers this clearly. Can you add specifics "
        "such as the product, plan, error code or date?"
    )


def _conflict_question(conflict: Conflict) -> str:
    claims = "; ".join(
        f"[{s.doc_id}:{s.chunk_id}] ({s.status}, effective {s.effective_date.isoformat()}) "
        f"says {' / '.join(s.values)}"
        for s in conflict.sides
    )
    return (
        f"Sources disagree: {claims}. Which one applies to your case, or should the "
        "document owners confirm?"
    )


def evaluate_gate(
    query: str, reranked: Sequence[ScoredChunk], *, threshold: float, top_n: int = 5
) -> GateDecision:
    validate_threshold(threshold)
    passing = [hit for hit in reranked[:top_n] if hit.score >= threshold]
    if not passing or not content_terms(query):
        return GateDecision(True, "low_evidence", [_low_evidence_question(query, reranked)])

    top = passing[0].chunk
    for dimension, values in top.meta.varies_by.items():
        listed = [v for v in values if mentions(top.search_text, v)]
        if len(listed) >= 2 and not any(mentions(query, v) for v in values):
            question = f"Which {dimension} are you asking about: {_or_list(listed)}?"
            return GateDecision(True, "missing_parameter", [question])

    conflicts = detect_conflicts(query, passing)
    unresolved = [c for c in conflicts if c.resolution == "unresolved"]
    if unresolved:
        questions = [_conflict_question(c) for c in unresolved]
        return GateDecision(True, "conflict", questions, conflicts=conflicts)

    active = [hit for hit in passing if hit.chunk.meta.status == "active"]
    if active:
        return GateDecision(False, context=active, conflicts=conflicts)
    stale = ", ".join(sorted({hit.chunk.doc_id for hit in passing}))
    warning = f"Only deprecated documents matched ({stale}); the answer may be out of date."
    return GateDecision(False, context=passing, conflicts=conflicts, warnings=[warning])
