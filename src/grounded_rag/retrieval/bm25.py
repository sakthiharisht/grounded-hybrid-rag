"""Okapi BM25 over an in-memory collection."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence


def bm25_scores(
    query_terms: Sequence[str],
    docs_terms: Sequence[Sequence[str]],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    n = len(docs_terms)
    if n == 0 or not query_terms:
        return [0.0] * n
    avgdl = sum(len(d) for d in docs_terms) / n or 1.0
    term_freqs = [Counter(d) for d in docs_terms]
    idf = {}
    for term in set(query_terms):
        df = sum(term in tf for tf in term_freqs)
        idf[term] = math.log(1 + (n - df + 0.5) / (df + 0.5))

    scores = []
    for tf, doc in zip(term_freqs, docs_terms, strict=True):
        norm = k1 * (1 - b + b * len(doc) / avgdl)
        scores.append(sum(idf[t] * tf[t] * (k1 + 1) / (tf[t] + norm) for t in query_terms if tf[t]))
    return scores
