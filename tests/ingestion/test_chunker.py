from datetime import date

from grounded_rag.ingestion.chunker import chunk_document, document_hash
from grounded_rag.ingestion.loaders import RawDocument, Section
from grounded_rag.models import DocumentMeta

META = DocumentMeta(
    doc_id="sop",
    tenant_id="acme",
    allowed_roles=("support",),
    effective_date=date(2026, 1, 1),
    status="active",
    source_uri="kb://acme/sop",
    title="SOP",
)


def _words(n: int, word: str = "alpha") -> str:
    return " ".join([word] * (n - 1)) + "."


def test_chunk_ids_are_positional_and_split_long_sections() -> None:
    doc = RawDocument(
        meta=META,
        sections=[
            Section(heading_path=("Intro",), body="Short intro."),
            Section(heading_path=("Empty",), body="   "),
            Section(
                heading_path=("Steps",),
                body="\n\n".join([_words(70), _words(70), _words(70)]),
            ),
        ],
    )
    chunks = chunk_document(doc, max_words=100)
    assert [c.chunk_id for c in chunks] == ["c0", "c1", "c2", "c3"]
    assert [c.heading_path for c in chunks] == [("Intro",), ("Steps",), ("Steps",), ("Steps",)]
    assert all(c.meta == META and c.doc_id == "sop" for c in chunks)


def test_oversized_paragraph_is_split_on_sentences() -> None:
    sentences = " ".join(f"Sentence number {i} has five words." for i in range(60))
    doc = RawDocument(meta=META, sections=[Section(heading_path=(), body=sentences)])
    chunks = chunk_document(doc, max_words=100)
    assert len(chunks) > 1
    assert all(len(c.text.split()) <= 100 for c in chunks)
    assert " ".join(c.text for c in chunks) == sentences


def test_document_hash_changes_with_text_and_metadata_only() -> None:
    doc = RawDocument(meta=META, sections=[Section(heading_path=("A",), body="Body text.")])
    base = document_hash(META, chunk_document(doc))
    assert base == document_hash(META, chunk_document(doc))

    edited = RawDocument(meta=META, sections=[Section(heading_path=("A",), body="Body text!")])
    assert document_hash(META, chunk_document(edited)) != base

    widened = META.model_copy(update={"allowed_roles": ("support", "finance")})
    assert document_hash(widened, chunk_document(doc)) != base


def test_non_positive_max_words_is_rejected() -> None:
    import pytest

    doc = RawDocument(meta=META, sections=[Section(heading_path=(), body="Some words here.")])
    with pytest.raises(ValueError, match="max_words"):
        chunk_document(doc, max_words=0)
