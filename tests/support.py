"""Plain helpers shared by tests (importable because pytest puts tests/ on sys.path)."""

from datetime import date

from grounded_rag.ingestion.loaders import RawDocument, Section
from grounded_rag.models import Chunk, DocumentMeta, ScoredChunk, Status
from grounded_rag.retrieval.embedders import HashingEmbedder

EMBEDDER = HashingEmbedder()


def make_meta(
    doc_id: str,
    *,
    status: Status = "active",
    effective: date = date(2026, 1, 1),
    tenant: str = "acme",
    roles: tuple[str, ...] = ("employee",),
    title: str | None = None,
    varies_by: dict[str, tuple[str, ...]] | None = None,
) -> DocumentMeta:
    return DocumentMeta(
        doc_id=doc_id,
        tenant_id=tenant,
        allowed_roles=roles,
        effective_date=effective,
        status=status,
        source_uri=f"kb://{tenant}/{doc_id}",
        title=title or doc_id.replace("-", " ").title(),
        varies_by=varies_by or {},
    )


def make_doc(
    doc_id: str, body: str, *, heading: tuple[str, ...] = (), **meta: object
) -> RawDocument:
    return RawDocument(make_meta(doc_id, **meta), [Section(heading_path=heading, body=body)])  # type: ignore[arg-type]


def make_chunk(
    doc_id: str, text: str, *, chunk_id: str = "c0", heading: tuple[str, ...] = (), **meta: object
) -> Chunk:
    doc_meta = make_meta(doc_id, **meta)  # type: ignore[arg-type]
    draft = Chunk(doc_id, chunk_id, heading, text, doc_meta)
    vector = EMBEDDER.embed_documents([draft.search_text])[0]
    return Chunk(doc_id, chunk_id, heading, text, doc_meta, vector)


def scored(*chunks: Chunk, start: float = 1.0) -> list[ScoredChunk]:
    """Rank chunks in the given order with descending scores."""
    return [ScoredChunk(c, start - i * 0.01) for i, c in enumerate(chunks)]
