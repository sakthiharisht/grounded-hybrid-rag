from support import EMBEDDER, make_chunk, scored

from grounded_rag.retrieval.rerank import rerank


def _ids(query: str, *chunks_text: tuple[str, str]) -> list[str]:
    chunks = [make_chunk(doc_id, text) for doc_id, text in chunks_text]
    ranked = rerank(query, EMBEDDER.embed_query(query), scored(*chunks))
    return [h.chunk.doc_id for h in ranked]


def test_rerank_penalises_missing_identifier() -> None:
    query = "What does BIL-4012 mean?"
    wrong = make_chunk("bil-4021", "BIL-4021: Currency mismatch between invoice and plan.")
    right = make_chunk("bil-4012", "BIL-4012: Seat limit exceeded for the subscription.")
    ranked = rerank(query, EMBEDDER.embed_query(query), scored(wrong, right))
    assert [h.chunk.doc_id for h in ranked] == ["bil-4012", "bil-4021"]
    assert ranked[1].score < 0.3 * ranked[0].score


def test_rerank_prefers_covering_the_rare_query_terms() -> None:
    assert _ids(
        "refund window for annual plans",
        ("pricing", "Annual plans are billed once a year. Monthly plans renew monthly."),
        ("refund", "Annual plans can request a refund within a 30 day window."),
    ) == ["refund", "pricing"]


def test_rerank_demotes_deprecated_passages() -> None:
    query = "account deletion grace period"
    old = make_chunk(
        "deletion-v1", "Account deletion has a grace period of 7 days.", status="deprecated"
    )
    new = make_chunk("deletion-v2", "Account deletion has a grace period of 30 days.")
    ranked = rerank(query, EMBEDDER.embed_query(query), scored(old, new))
    assert [h.chunk.doc_id for h in ranked] == ["deletion-v2", "deletion-v1"]


def test_rerank_scores_in_unit_interval() -> None:
    query = "uptime SLA for enterprise customers"
    chunks = [
        make_chunk("sla", "Enterprise uptime SLA is 99.95% per month."),
        make_chunk("hr", "Meal allowance is $75 per day."),
        make_chunk("empty", "."),
    ]
    ranked = rerank(query, EMBEDDER.embed_query(query), scored(*chunks))
    assert all(0.0 <= h.score <= 1.0 for h in ranked)
    assert ranked[0].chunk.doc_id == "sla"
    assert rerank("the of and", EMBEDDER.embed_query("the of and"), scored(*chunks))
