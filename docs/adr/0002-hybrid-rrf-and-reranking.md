# ADR 0002: Hybrid retrieval with RRF, version weights and a conservative reranker

- Status: accepted
- Date: 2026-12-10

## Context

Business documentation mixes two kinds of queries:

- **Exact strings**: error codes (`BIL-4012`), SKUs, acronyms. Dense embeddings blur
  near-identical codes (`BIL-4012` vs `BIL-4021`), and changelogs that mention a code in
  passing compete with the record that defines it.
- **Paraphrase**: "how long is a token good for" vs "tokens are valid for 60 minutes".
  Lexical search misses these.

On top of that, deprecated and current versions of the same policy often say almost the
same thing with different numbers.

## Decision

1. **Two candidate lists, both ACL-filtered** (ADR 0001): lexical (BM25 in the SQLite
   fallback, `tsvector` + `ts_rank_cd` in Postgres) and dense (cosine; pgvector in
   Postgres).
2. **Reciprocal Rank Fusion** with *k* = 60. RRF uses ranks, never raw scores, so
   BM25 and cosine never need to share a scale.
3. **Version weights**: deprecated documents × 0.5; a recency half-life of 3 years with
   a floor of 0.8. Nothing is dropped: deprecated documents stay retrievable and are
   demoted.
4. **Conservative rerank** of the top 20 into [0, 1]:
   `0.6 × IDF-weighted coverage of query terms + 0.4 × cosine`, × 0.25 when an
   identifier in the query is missing from the passage, × 0.7 for deprecated passages.
5. **Conflict detection** on the passages that pass the gate: for each document, take the
   sentence that best answers the query and carries a quantity (money, percentage,
   duration). Two documents conflict when those sentences state disjoint values of the
   same kind. Active vs deprecated is *superseded*; active vs active is *unresolved* and
   triggers abstention (ADR 0003). When the query names a `varies_by` facet value (a
   plan, a region), only sentences mentioning it count, so "Starter costs $19" never
   conflicts with "Pro costs $59".

## Evidence

`make eval` runs the same golden set through `dense`, `hybrid` and `full`. With
`BAAI/bge-small-en-v1.5`:

- The reranker lifts MRR from 0.919 (dense) to 0.984 and exact-ID answer accuracy from
  87.5% to 100%.
- RRF alone does **not** beat dense on MRR on this corpus (0.882 vs 0.919). BM25 surfaces
  passing mentions, such as changelog lines, as readily as the defining record. RRF's
  value shows up end to end (deprecated-trap accuracy 50% → 83%), and the reranker is
  what restores ranking quality.

## Consequences

- The reranker is deterministic and explainable, and costs no model call. It is weaker
  than a cross-encoder at paraphrase: the one full-pipeline miss on the golden set is a
  paraphrase ("deleted… permanently removed" vs "deletion… permanent").
- The conflict detector only sees quantities. Contradictions in prose ("is allowed" vs
  "is not allowed") are not detected.
- Swapping in a cross-encoder means re-running `make calibrate` (ADR 0003), because
  the score scale changes.

## Alternatives considered

- **Dense only**: fails exact IDs and deprecation (see the benchmark).
- **Weighted score sum instead of RRF**: needs per-retriever normalisation that drifts
  with the corpus.
- **LLM reranker or judge**: better recall on paraphrase, but adds cost, latency and a
  second model whose mistakes the abstention gate would inherit. It is a reasonable
  opt-in later.
