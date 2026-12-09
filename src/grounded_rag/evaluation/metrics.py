"""Retrieval and end-to-end metrics, kept apart so retrieval and reasoning failures stay apart."""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence

import numpy as np

from grounded_rag.evaluation.dataset import EvalItem
from grounded_rag.models import DocumentMeta, Principal, QAResponse, ScoredChunk


def unique_doc_ids(hits: Sequence[ScoredChunk]) -> list[str]:
    return list(dict.fromkeys(hit.chunk.doc_id for hit in hits))


def recall_at_k(ranked: Sequence[str], relevant: Collection[str], k: int) -> float:
    return len(set(ranked[:k]) & set(relevant)) / len(relevant) if relevant else 0.0


def mrr(ranked: Sequence[str], relevant: Collection[str]) -> float:
    return next((1.0 / rank for rank, d in enumerate(ranked, start=1) if d in relevant), 0.0)


def ndcg_at_k(ranked: Sequence[str], relevant: Collection[str], k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 2) for i, d in enumerate(ranked[:k]) if d in relevant)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal if ideal else 0.0


def acl_violations(
    hits: Sequence[ScoredChunk],
    principal: Principal,
    oracle: Mapping[tuple[str, str], DocumentMeta],
) -> int:
    """Count returned chunks the caller may not see, judged by the corpus files' own metadata."""
    violations = 0
    for hit in hits:
        truth = oracle.get((hit.chunk.meta.tenant_id, hit.chunk.doc_id))
        allowed = (
            truth is not None
            and truth.tenant_id == principal.tenant_id
            and bool(principal.roles & set(truth.allowed_roles))
        )
        violations += not allowed
    return violations


def abstention_precision_recall(
    outcomes: Sequence[tuple[bool, bool]],
) -> tuple[float | None, float]:
    """``outcomes`` are (should_abstain, did_abstain). Precision is None if it never abstained."""
    right_to_abstain = [should for should, did in outcomes if did]
    did_abstain = [did for should, did in outcomes if should]
    precision = sum(right_to_abstain) / len(right_to_abstain) if right_to_abstain else None
    recall = sum(did_abstain) / len(did_abstain) if did_abstain else 0.0
    return precision, recall


def answer_correct(item: EvalItem, response: QAResponse) -> bool:
    if item.expected_status == "ABSTAINED":
        return response.status == "ABSTAINED"
    if response.status != "ANSWERED" or response.answer is None:
        return False
    answer = response.answer.lower()
    return all(s.lower() in answer for s in item.must_include) and not any(
        s.lower() in answer for s in item.must_not_include
    )


def p95(values: Sequence[float]) -> float:
    return float(np.percentile(values, 95)) if values else 0.0
