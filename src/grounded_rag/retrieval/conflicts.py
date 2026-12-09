"""Cross-document conflict detection on quantity-bearing claims.

For each document among the relevant passages, pick the sentence that best answers the
query and carries a quantity (money, percentage, duration). Two documents conflict when
those sentences state the same kind of quantity with no value in common. Active vs
deprecated is reported as ``superseded``; active vs active is ``unresolved`` and must not
be settled by picking one.

When the query names a facet value (for example a plan, via ``varies_by``), only
sentences that mention that value are eligible, so "Starter costs $19" never conflicts
with "Pro costs $59".
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations

from grounded_rag.models import Chunk, Conflict, ConflictSide, ScoredChunk
from grounded_rag.text import (
    content_terms,
    content_tokens,
    idf,
    quantities,
    split_sentences,
    weighted_coverage,
)


@dataclass(frozen=True)
class _Claim:
    chunk: Chunk
    sentence: str
    quantities: dict[str, set[str]]
    terms: frozenset[str]


def mentions(text: str, value: str) -> bool:
    return re.search(rf"\b{re.escape(value.lower())}\b", text.lower()) is not None


def _query_facets(query: str, passages: Sequence[ScoredChunk]) -> list[set[str]]:
    """Facet values the query names, grouped by dimension."""
    dimensions: dict[str, set[str]] = {}
    for hit in passages:
        for name, values in hit.chunk.meta.varies_by.items():
            dimensions.setdefault(name, set()).update(values)
    named = [{v for v in values if mentions(query, v)} for values in dimensions.values()]
    return [values for values in named if values]


def _claims(query: str, passages: Sequence[ScoredChunk]) -> dict[str, list[_Claim]]:
    facets = _query_facets(query, passages)
    by_doc: dict[str, list[_Claim]] = {}
    for hit in passages:
        chunk = hit.chunk
        context = " ".join((chunk.meta.title, *chunk.heading_path))
        for sentence in split_sentences(chunk.text):
            found = quantities(sentence)
            scope = f"{' '.join(chunk.heading_path)} {sentence}"
            if not found or any(not any(mentions(scope, v) for v in vs) for vs in facets):
                continue
            terms = frozenset(content_tokens(f"{context} {sentence}"))
            by_doc.setdefault(chunk.doc_id, []).append(_Claim(chunk, sentence, found, terms))
    return by_doc


def _side(claim: _Claim, kind: str) -> ConflictSide:
    meta = claim.chunk.meta
    return ConflictSide(
        doc_id=claim.chunk.doc_id,
        chunk_id=claim.chunk.chunk_id,
        status=meta.status,
        effective_date=meta.effective_date,
        sentence=claim.sentence,
        values=sorted(claim.quantities[kind]),
    )


def detect_conflicts(
    query: str, passages: Sequence[ScoredChunk], *, min_coverage: float = 0.5
) -> list[Conflict]:
    terms = content_terms(query)
    by_doc = _claims(query, passages)
    if not terms or len(by_doc) < 2:
        return []
    weights = idf(terms, [c.terms for claims in by_doc.values() for c in claims])

    best: list[_Claim] = []
    for claims in by_doc.values():
        claim = max(claims, key=lambda c: weighted_coverage(terms, c.terms, weights))
        if weighted_coverage(terms, claim.terms, weights) >= min_coverage:
            best.append(claim)

    conflicts = []
    for a, b in combinations(best, 2):
        statuses = {a.chunk.meta.status, b.chunk.meta.status}
        if statuses == {"deprecated"}:
            continue
        for kind in sorted(a.quantities.keys() & b.quantities.keys()):
            if a.quantities[kind].isdisjoint(b.quantities[kind]):
                conflicts.append(
                    Conflict(
                        quantity=kind,
                        resolution="unresolved" if statuses == {"active"} else "superseded",
                        sides=[_side(a, kind), _side(b, kind)],
                    )
                )
    return conflicts
