"""Conservative second-stage reranker.

A passage scores well only if it covers the query's informative terms and is close in
embedding space. A passage that lacks an exact identifier from the query (``BIL-4012``)
is heavily penalised: near-miss codes are the classic dense-retrieval failure.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from grounded_rag.models import ScoredChunk
from grounded_rag.text import content_terms, content_tokens, identifiers, idf, weighted_coverage


@dataclass(frozen=True)
class RerankWeights:
    coverage: float = 0.6
    dense: float = 0.4
    missing_identifier: float = 0.25
    deprecated: float = 0.7


def rerank(
    query: str,
    query_vec: NDArray[np.float32],
    candidates: Sequence[ScoredChunk],
    weights: RerankWeights = RerankWeights(),
) -> list[ScoredChunk]:
    """Return candidates re-scored into [0, 1], best first."""
    terms = content_terms(query)
    term_sets = [set(content_tokens(h.chunk.search_text)) for h in candidates]
    term_weights = idf(terms, term_sets)
    query_ids = identifiers(query)

    reranked = []
    for hit, chunk_terms in zip(candidates, term_sets, strict=True):
        chunk = hit.chunk
        coverage = weighted_coverage(terms, chunk_terms, term_weights)
        similarity = 0.0 if chunk.embedding is None else float(chunk.embedding @ query_vec)
        score = weights.coverage * coverage + weights.dense * min(max(similarity, 0.0), 1.0)
        if query_ids and not query_ids <= identifiers(chunk.search_text):
            score *= weights.missing_identifier
        if chunk.meta.status == "deprecated":
            score *= weights.deprecated
        reranked.append(ScoredChunk(chunk, score))
    return sorted(reranked, key=lambda h: -h.score)
