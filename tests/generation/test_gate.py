from datetime import date

import pytest
from support import make_chunk, scored

from grounded_rag.generation.gate import evaluate_gate
from grounded_rag.models import ScoredChunk

PLANS = {"plan": ("Starter", "Pro", "Enterprise")}


def _sla() -> list[ScoredChunk]:
    chunk = make_chunk(
        "sla-uptime",
        "Pro plan uptime is 99.9% per month. Enterprise plan uptime is 99.95% per month.",
        title="Uptime SLA",
        varies_by=PLANS,
    )
    return scored(chunk, start=0.9)


def test_gate_abstains_below_threshold_naming_missing_terms() -> None:
    decision = evaluate_gate(
        "What is the uptime SLA for the Mars region?",
        scored(*[h.chunk for h in _sla()], start=0.2),
        threshold=0.5,
    )
    assert decision.abstain
    assert decision.reason == "low_evidence"
    assert decision.context == []
    assert "'mars'" in decision.clarifying_questions[0]
    assert "'uptime'" not in decision.clarifying_questions[0]


def test_gate_abstains_on_empty_content_terms() -> None:
    decision = evaluate_gate("what is the?", _sla(), threshold=0.1)
    assert decision.abstain
    assert decision.reason == "low_evidence"
    assert decision.clarifying_questions


def test_gate_asks_for_plan_when_values_vary() -> None:
    decision = evaluate_gate("What is the uptime SLA?", _sla(), threshold=0.5)
    assert decision.abstain
    assert decision.reason == "missing_parameter"
    assert decision.clarifying_questions == ["Which plan are you asking about: Pro or Enterprise?"]

    named = evaluate_gate("What is the uptime SLA for Enterprise?", _sla(), threshold=0.5)
    assert not named.abstain


def test_gate_abstains_on_unresolved_conflict_citing_both_sides() -> None:
    pricing = make_chunk(
        "pricing-2026", "Pro: $49 per user per month.", heading=("Plans",), varies_by=PLANS
    )
    memo = make_chunk(
        "memo-pro-price",
        "From October 1, 2026 the Pro plan costs $59 per user per month.",
        effective=date(2026, 9, 15),
    )
    decision = evaluate_gate(
        "How much does the Pro plan cost per user per month?", scored(pricing, memo), threshold=0.3
    )
    assert decision.abstain
    assert decision.reason == "conflict"
    question = decision.clarifying_questions[0]
    for expected in ("[pricing-2026:c0]", "[memo-pro-price:c0]", "$49", "$59", "2026-09-15"):
        assert expected in question
    assert decision.conflicts[0].resolution == "unresolved"


def test_gate_drops_deprecated_when_active_present() -> None:
    current = make_chunk("refund-v3", "Annual plans can be refunded within 30 days of purchase.")
    old = make_chunk(
        "refund-v2", "Annual plans can be refunded within 14 days of purchase.", status="deprecated"
    )
    decision = evaluate_gate(
        "What is the refund window for annual plans?", scored(current, old), threshold=0.3
    )
    assert not decision.abstain
    assert [h.chunk.doc_id for h in decision.context] == ["refund-v3"]
    assert [c.resolution for c in decision.conflicts] == ["superseded"]

    only_old = evaluate_gate(
        "What is the refund window for annual plans?", scored(old), threshold=0.3
    )
    assert [h.chunk.doc_id for h in only_old.context] == ["refund-v2"]
    assert "deprecated" in only_old.warnings[0]


def test_low_evidence_message_reveals_nothing_beyond_the_query() -> None:
    secret = make_chunk("falcon-memo", "Project Falcon budget is $120M.", title="Falcon Memo")
    decision = evaluate_gate(
        "What is the budget for project falcon?", scored(secret, start=0.1), threshold=0.5
    )
    message = " ".join(decision.clarifying_questions)
    assert "Falcon Memo" not in message
    assert "falcon-memo" not in message
    assert "$120M" not in message


def test_gate_rejects_a_threshold_that_would_disable_it() -> None:
    with pytest.raises(ValueError, match="threshold"):
        evaluate_gate("What is the uptime SLA?", _sla(), threshold=0.0)
