"""Idempotent, incremental indexing: unchanged documents are skipped, changed ones replaced."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from grounded_rag.ingestion.chunker import DEFAULT_MAX_WORDS, chunk_document, document_hash
from grounded_rag.ingestion.loaders import RawDocument
from grounded_rag.retrieval.embedders import Embedder
from grounded_rag.retrieval.store import ChunkStore


@dataclass
class IngestReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)


def ingest(
    docs: Iterable[RawDocument],
    store: ChunkStore,
    embedder: Embedder,
    *,
    max_words: int = DEFAULT_MAX_WORDS,
    prune: bool = False,
) -> IngestReport:
    """Index ``docs``. With ``prune``, ``docs`` is the source of truth: anything else in the
    store is deleted, including a document's old copy after it moved to another tenant."""
    store.ensure_embedder(embedder.name, embedder.dim)
    report = IngestReport()
    seen: set[tuple[str, str]] = set()
    for doc in docs:
        meta = doc.meta
        seen.add((meta.tenant_id, meta.doc_id))
        key = f"{meta.tenant_id}/{meta.doc_id}"
        chunks = chunk_document(doc, max_words)
        digest = document_hash(meta, chunks)
        previous = store.get_document_hash(meta.tenant_id, meta.doc_id)
        if previous == digest:
            report.unchanged.append(key)
            continue
        embeddings = embedder.embed_documents([c.search_text for c in chunks])
        store.replace_document(meta, digest, chunks, embeddings)
        (report.added if previous is None else report.updated).append(key)
    if prune:
        for tenant_id, doc_id in sorted(set(store.list_documents()) - seen):
            store.delete_document(tenant_id, doc_id)
            report.removed.append(f"{tenant_id}/{doc_id}")
    return report
