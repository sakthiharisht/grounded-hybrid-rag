"""One contract, every backend: ACLs are applied inside the candidate query."""

import pytest
from support import EMBEDDER, make_doc

from grounded_rag.ingestion.pipeline import ingest
from grounded_rag.models import AccessDeniedError, Principal
from grounded_rag.retrieval.store import ChunkStore, EmbedderMismatchError

ACME_EMPLOYEE = Principal(tenant_id="acme", roles=frozenset({"employee"}))


def _both(store: ChunkStore, principal: Principal, query: str, k: int = 10) -> list[list[str]]:
    lexical = store.lexical_search(principal, query, k)
    dense = store.vector_search(principal, EMBEDDER.embed_query(query), k)
    return [
        [s.chunk.meta.tenant_id + "/" + s.chunk.doc_id for s in hits] for hits in (lexical, dense)
    ]


def test_other_tenant_never_returned(store: ChunkStore) -> None:
    ingest(
        [
            make_doc("refund", "The refund window is 30 days."),
            make_doc("refund-globex", "The refund window is 60 days.", tenant="globex"),
        ],
        store,
        EMBEDDER,
        prune=False,
    )
    for hits in _both(store, ACME_EMPLOYEE, "refund window days"):
        assert hits == ["acme/refund"]


def test_role_filter_applies_before_ranking(store: ChunkStore) -> None:
    ingest(
        [
            make_doc("margin", "Gross margin target is 78 percent.", roles=("finance",)),
            make_doc("handbook", "Our margin of safety for travel is one day."),
            make_doc("pricing", "Pricing targets a healthy gross profile."),
            make_doc("ops", "Ops target: percent of tickets solved in one day."),
        ],
        store,
        EMBEDDER,
        prune=False,
    )
    for hits in _both(store, ACME_EMPLOYEE, "gross margin target percent", k=3):
        assert "acme/margin" not in hits
        assert len(hits) == 3, "filtering after LIMIT would return fewer than k results"

    finance = Principal(tenant_id="acme", roles=frozenset({"finance"}))
    for hits in _both(store, finance, "gross margin target percent", k=1):
        assert hits == ["acme/margin"]


@pytest.mark.parametrize(
    "principal",
    [
        Principal.model_construct(tenant_id="acme", roles=frozenset()),
        Principal.model_construct(tenant_id="", roles=frozenset({"employee"})),
        Principal.model_construct(tenant_id="acme", roles=frozenset({" "})),
    ],
)
def test_empty_roles_fail_closed(store: ChunkStore, principal: Principal) -> None:
    ingest([make_doc("refund", "The refund window is 30 days.")], store, EMBEDDER, prune=False)
    with pytest.raises(AccessDeniedError):
        store.lexical_search(principal, "refund", 5)
    with pytest.raises(AccessDeniedError):
        store.vector_search(principal, EMBEDDER.embed_query("refund"), 5)


def test_exact_identifier_ranks_first_lexically(store: ChunkStore) -> None:
    ingest(
        [
            make_doc("bil-4021", "BIL-4021 Currency mismatch between invoice and plan."),
            make_doc("bil-4012", "BIL-4012 Seat limit exceeded for the subscription."),
            make_doc("bil-4002", "BIL-4002 Invoice already paid."),
        ],
        store,
        EMBEDDER,
        prune=False,
    )
    hits = store.lexical_search(ACME_EMPLOYEE, "What does error BIL-4012 mean?", 3)
    assert hits[0].chunk.doc_id == "bil-4012"


def test_reingest_is_idempotent_and_replaces_changed_docs(store: ChunkStore) -> None:
    docs = [
        make_doc("refund", "Refunds within 14 days.\n\n" + "Filler words. " * 200),
        make_doc("sla", "Uptime is 99.9 percent."),
    ]
    first = ingest(docs, store, EMBEDDER, prune=False)
    assert (first.added, first.updated, first.unchanged) == (["acme/refund", "acme/sla"], [], [])

    second = ingest(docs, store, EMBEDDER, prune=False)
    assert second.unchanged == ["acme/refund", "acme/sla"]
    assert second.added == second.updated == []

    third = ingest([make_doc("refund", "Refunds within 30 days.")], store, EMBEDDER, prune=False)
    assert third.updated == ["acme/refund"]
    hits = store.lexical_search(ACME_EMPLOYEE, "refunds within days filler", 10)
    refund_texts = [h.chunk.text for h in hits if h.chunk.doc_id == "refund"]
    assert refund_texts == ["Refunds within 30 days."]


def test_store_refuses_embedder_switch(store: ChunkStore) -> None:
    ingest([make_doc("refund", "Refunds within 30 days.")], store, EMBEDDER, prune=False)
    store.ensure_embedder(EMBEDDER.name, EMBEDDER.dim)
    with pytest.raises(EmbedderMismatchError):
        store.ensure_embedder("fastembed:BAAI/bge-small-en-v1.5", 384)


@pytest.mark.parametrize(
    "query", ["'; DROP TABLE chunks; --", "!&|:*()<->", "", "   ", "\\x00 % _ été"]
)
def test_lexical_search_handles_metacharacters(store: ChunkStore, query: str) -> None:
    ingest([make_doc("refund", "Refunds within 30 days.")], store, EMBEDDER, prune=False)
    store.lexical_search(ACME_EMPLOYEE, query, 5)
    assert store.lexical_search(ACME_EMPLOYEE, "refunds", 5)[0].chunk.doc_id == "refund"


def test_same_doc_id_in_two_tenants_is_isolated(store: ChunkStore) -> None:
    ingest(
        [
            make_doc("refund-policy", "Acme refunds within 30 days."),
            make_doc("refund-policy", "Globex refunds within 60 days.", tenant="globex"),
        ],
        store,
        EMBEDDER,
        prune=False,
    )
    ingest(
        [make_doc("refund-policy", "Globex refunds within 90 days.", tenant="globex")],
        store,
        EMBEDDER,
        prune=False,
    )
    acme = store.lexical_search(ACME_EMPLOYEE, "refunds within days", 5)
    assert [h.chunk.text for h in acme] == ["Acme refunds within 30 days."]
    globex = Principal(tenant_id="globex", roles=frozenset({"employee"}))
    assert [h.chunk.text for h in store.lexical_search(globex, "refunds", 5)] == [
        "Globex refunds within 90 days."
    ]


def test_vector_search_returns_embeddings_sorted_by_score(store: ChunkStore) -> None:
    ingest(
        [
            make_doc("refund", "Annual plans can request a refund within 30 days."),
            make_doc("webhooks", "Webhooks are retried with exponential backoff."),
        ],
        store,
        EMBEDDER,
        prune=False,
    )
    hits = store.vector_search(ACME_EMPLOYEE, EMBEDDER.embed_query("refund for annual plans"), 2)
    assert [h.chunk.doc_id for h in hits] == ["refund", "webhooks"]
    assert hits[0].score >= hits[1].score
    assert all(h.chunk.embedding is not None for h in hits)


def test_prune_removes_documents_missing_from_the_corpus(store: ChunkStore) -> None:
    ingest(
        [
            make_doc("refund", "Refunds within 30 days."),
            make_doc("old-memo", "Refunds are instant."),
        ],
        store,
        EMBEDDER,
        prune=False,
    )
    report = ingest([make_doc("refund", "Refunds within 30 days.")], store, EMBEDDER, prune=True)
    assert report.removed == ["acme/old-memo"]
    assert [h.chunk.doc_id for h in store.lexical_search(ACME_EMPLOYEE, "refunds", 5)] == ["refund"]


def test_moving_a_document_to_another_tenant_removes_the_old_copy(store: ChunkStore) -> None:
    ingest([make_doc("falcon", "Project Falcon budget is large.")], store, EMBEDDER, prune=False)
    moved = [make_doc("falcon", "Project Falcon budget is large.", tenant="globex")]
    report = ingest(moved, store, EMBEDDER, prune=True)
    assert report.removed == ["acme/falcon"]
    assert store.lexical_search(ACME_EMPLOYEE, "project falcon budget", 5) == []


@pytest.mark.parametrize("k", [0, -1])
def test_non_positive_k_is_rejected(store: ChunkStore, k: int) -> None:
    ingest([make_doc("refund", "Refunds within 30 days.")], store, EMBEDDER, prune=False)
    with pytest.raises(ValueError, match="k"):
        store.lexical_search(ACME_EMPLOYEE, "refunds", k)
    with pytest.raises(ValueError, match="k"):
        store.vector_search(ACME_EMPLOYEE, EMBEDDER.embed_query("refunds"), k)


def test_ingest_requires_an_explicit_prune_choice(store: ChunkStore) -> None:
    with pytest.raises(TypeError):
        ingest([make_doc("refund", "Refunds within 30 days.")], store, EMBEDDER)  # type: ignore[call-arg]


def test_query_side_embedder_check(store: ChunkStore) -> None:
    store.check_embedder("fastembed:BAAI/bge-small-en-v1.5", 384)  # empty index: nothing to mix
    ingest([make_doc("refund", "Refunds within 30 days.")], store, EMBEDDER, prune=False)
    store.check_embedder(EMBEDDER.name, EMBEDDER.dim)
    with pytest.raises(EmbedderMismatchError):
        store.check_embedder("fastembed:BAAI/bge-small-en-v1.5", 384)
