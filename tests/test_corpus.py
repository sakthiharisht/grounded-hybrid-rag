"""The shipped corpus and eval sets are data, but the benchmark is only as good as they are."""

from collections import Counter
from pathlib import Path

from grounded_rag.evaluation.dataset import load_items
from grounded_rag.ingestion.chunker import chunk_document
from grounded_rag.ingestion.loaders import load_corpus

ROOT = Path(__file__).resolve().parents[1]
DOCS = load_corpus(ROOT / "data" / "corpus")
BY_KEY = {(d.meta.tenant_id, d.meta.doc_id): d.meta for d in DOCS}
GOLDEN = load_items(ROOT / "evals" / "golden.jsonl")
CALIBRATION = load_items(ROOT / "evals" / "calibration.jsonl")


def test_corpus_has_40_plus_valid_docs_across_two_tenants() -> None:
    assert len(DOCS) >= 40
    assert {d.meta.tenant_id for d in DOCS} == {"acme", "globex"}
    assert {d.meta.status for d in DOCS} == {"active", "deprecated"}
    suffixes = {p.suffix for p in (ROOT / "data" / "corpus").rglob("*.*")}
    assert {".md", ".html", ".json"} <= suffixes
    assert all(chunk_document(d) for d in DOCS)


def test_golden_has_40_items_with_valid_doc_refs_and_categories() -> None:
    assert len(GOLDEN) == 40
    assert len({item.id for item in GOLDEN}) == 40
    assert Counter(item.category for item in GOLDEN) == {
        "exact_id": 8,
        "semantic": 9,
        "deprecated_trap": 6,
        "acl_trap": 6,
        "conflict": 3,
        "missing_parameter": 3,
        "unanswerable": 5,
    }
    for item in [*GOLDEN, *CALIBRATION]:
        for doc_id in item.relevant_doc_ids:
            assert (item.tenant_id, doc_id) in BY_KEY, (item.id, doc_id)
        if item.expected_status == "ANSWERED":
            assert item.relevant_doc_ids, item.id
            assert item.must_include, item.id


def test_relevant_docs_are_visible_to_question_principal() -> None:
    for item in [*GOLDEN, *CALIBRATION]:
        principal = item.principal
        for doc_id in item.relevant_doc_ids:
            meta = BY_KEY[(principal.tenant_id, doc_id)]
            assert principal.roles & set(meta.allowed_roles), (item.id, doc_id)


def test_calibration_questions_disjoint_from_golden() -> None:
    assert len(CALIBRATION) >= 12
    assert {i.expected_status for i in CALIBRATION} == {"ANSWERED", "ABSTAINED"}
    golden_questions = {i.question.lower() for i in GOLDEN}
    assert not golden_questions & {i.question.lower() for i in CALIBRATION}
