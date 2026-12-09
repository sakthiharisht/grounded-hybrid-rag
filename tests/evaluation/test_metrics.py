import math
from pathlib import Path

import pytest
from support import make_chunk, make_meta

from grounded_rag.config import Settings
from grounded_rag.evaluation.dataset import EvalItem, load_items
from grounded_rag.evaluation.metrics import (
    abstention_precision_recall,
    acl_violations,
    answer_correct,
    mrr,
    ndcg_at_k,
    p95,
    recall_at_k,
)
from grounded_rag.evaluation.runner import ModeMetrics, check_gates, run_eval
from grounded_rag.models import Principal, QAResponse, ScoredChunk

ROOT = Path(__file__).resolve().parents[2]
ACME = Principal(tenant_id="acme", roles=frozenset({"employee"}))


def test_recall_mrr_ndcg_known_values() -> None:
    assert recall_at_k(["a", "x", "b", "y"], {"a", "b"}, 5) == 1.0
    assert recall_at_k(["a", "x", "b"], {"a", "b"}, 1) == 0.5
    assert mrr(["a", "x"], {"a"}) == 1.0
    assert mrr(["x", "a"], {"a"}) == 0.5
    assert mrr(["x"], {"a"}) == 0.0
    expected = (1 / math.log2(3) + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    assert ndcg_at_k(["x", "a", "b"], {"a", "b"}, 5) == pytest.approx(expected)


def test_acl_oracle_flags_foreign_chunk() -> None:
    own = make_chunk("refund", "text")
    foreign = make_chunk("refund", "text", tenant="globex")
    restricted = make_chunk("margin", "text", roles=("finance",))
    oracle = {
        ("acme", "refund"): own.meta,
        ("globex", "refund"): foreign.meta,
        ("acme", "margin"): restricted.meta,
    }
    assert acl_violations([ScoredChunk(own, 1.0)], ACME, oracle) == 0
    assert acl_violations([ScoredChunk(foreign, 1.0)], ACME, oracle) == 1
    assert acl_violations([ScoredChunk(restricted, 1.0)], ACME, oracle) == 1
    # The oracle, not the store's copy of the metadata, decides.
    widened = {("acme", "refund"): make_meta("refund", roles=("finance",))}
    assert acl_violations([ScoredChunk(own, 1.0)], ACME, widened) == 1


def test_abstention_precision_undefined_when_never_abstains() -> None:
    assert abstention_precision_recall([(True, False), (False, False)]) == (None, 0.0)
    assert abstention_precision_recall([(True, True), (False, True), (True, False)]) == (0.5, 0.5)


def test_answer_correct_checks_includes_and_excludes() -> None:
    item = EvalItem(
        id="q",
        category="deprecated_trap",
        question="?",
        tenant_id="acme",
        roles=["employee"],
        expected_status="ANSWERED",
        relevant_doc_ids=["refund-policy-v3"],
        must_include=["30 days"],
        must_not_include=["14 days"],
    )
    assert answer_correct(item, QAResponse(status="ANSWERED", answer="Within 30 DAYS."))
    assert not answer_correct(item, QAResponse(status="ANSWERED", answer="30 days or 14 days"))
    assert not answer_correct(item, QAResponse(status="ABSTAINED"))


def test_p95_interpolates() -> None:
    assert p95([float(v) for v in range(1, 101)]) == pytest.approx(95.05)
    assert p95([]) == 0.0


def _metrics(**overrides: float | None) -> ModeMetrics:
    values: dict[str, float | None] = {
        "recall_at_5": 0.9,
        "mrr": 0.8,
        "ndcg_at_5": 0.8,
        "acl_leakage_rate": 0.0,
        "faithfulness": 1.0,
        "citation_accuracy": 1.0,
        "abstention_precision": 1.0,
        "abstention_recall": 1.0,
        "answer_accuracy": 1.0,
        "p95_latency_ms": 5.0,
        "cost_per_query_usd": 0.0,
        "tokens_per_query": 100.0,
    }
    values.update(overrides)
    return ModeMetrics(mode="full", **values)  # type: ignore[arg-type]


def test_gate_check_reports_regression() -> None:
    gates = {"recall_at_5_min": 0.85, "abstention_precision_min": 0.9, "acl_leakage_rate_max": 0.0}
    assert check_gates([_metrics()], gates) == []
    failures = check_gates(
        [_metrics(recall_at_5=0.5, abstention_precision=None, acl_leakage_rate=0.025)], gates
    )
    assert len(failures) == 3
    assert any("recall_at_5" in f for f in failures)
    assert any("acl_leakage_rate" in f for f in failures)


def test_eval_runs_end_to_end_with_zero_leakage() -> None:
    items = load_items(ROOT / "evals" / "golden.jsonl")
    report = run_eval(Settings(), items, corpus_dir=ROOT / "data" / "corpus")
    assert [m.mode for m in report.modes] == ["dense", "hybrid", "full"]
    assert all(m.acl_leakage_rate == 0.0 for m in report.modes)
    dense, _, full = report.modes
    dense_reasons = {r["abstain_reason"] for r in report.questions if r["mode"] == "dense"}
    assert dense_reasons <= {None, "low_evidence"}, "baselines have no gate"
    assert full.abstention_recall > dense.abstention_recall
    assert full.abstention_recall > 0.5
    assert len(report.questions) == 3 * len(items)
