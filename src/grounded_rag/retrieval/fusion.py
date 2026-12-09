"""Reciprocal Rank Fusion plus version-aware weighting."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

from grounded_rag.models import Chunk, ScoredChunk


def rrf_fuse(rankings: Sequence[Sequence[ScoredChunk]], k: int = 60) -> list[ScoredChunk]:
    """Sum ``1 / (k + rank)`` across rankings; raw scores from different retrievers never mix."""
    scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            key = hit.chunk.citation
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            chunks.setdefault(key, hit.chunk)
    order = sorted(scores, key=lambda key: (-scores[key], key))
    return [ScoredChunk(chunks[key], scores[key]) for key in order]


def apply_version_weights(
    hits: Sequence[ScoredChunk],
    *,
    as_of: date,
    deprecated_weight: float = 0.5,
    half_life_days: int = 1095,
    recency_floor: float = 0.8,
) -> list[ScoredChunk]:
    """Demote deprecated documents and, gently, older ones. Nothing is dropped."""

    def weight(chunk: Chunk) -> float:
        status = deprecated_weight if chunk.meta.status == "deprecated" else 1.0
        age_days = max((as_of - chunk.meta.effective_date).days, 0)
        return status * float(max(recency_floor, 0.5 ** (age_days / half_life_days)))

    weighted = [ScoredChunk(h.chunk, h.score * weight(h.chunk)) for h in hits]
    return sorted(weighted, key=lambda h: -h.score)
