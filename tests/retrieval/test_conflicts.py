from datetime import date

from support import make_chunk, scored

from grounded_rag.models import Chunk
from grounded_rag.retrieval.conflicts import detect_conflicts

PLANS = {"plan": ("Starter", "Pro", "Enterprise")}


def _pricing() -> Chunk:
    return make_chunk(
        "pricing-2026",
        "Starter: $19 per user per month. Pro: $49 per user per month.",
        heading=("Plans",),
        varies_by=PLANS,
    )


def _memo() -> Chunk:
    return make_chunk(
        "memo-pro-price",
        "Effective October 1, 2026, the Pro plan costs $59 per user per month for new customers.",
        effective=date(2026, 9, 15),
    )


def test_active_vs_active_price_conflict_unresolved() -> None:
    query = "How much does the Pro plan cost per user per month?"
    conflicts = detect_conflicts(query, scored(_pricing(), _memo()))
    assert len(conflicts) == 1
    conflict = conflicts[0]
    assert (conflict.quantity, conflict.resolution) == ("money", "unresolved")
    assert {(s.doc_id, tuple(s.values)) for s in conflict.sides} == {
        ("pricing-2026", ("$49",)),
        ("memo-pro-price", ("$59",)),
    }


def test_active_vs_deprecated_superseded() -> None:
    query = "What is the refund window for annual plans?"
    current = make_chunk("refund-v3", "Annual plans can be refunded within 30 days of purchase.")
    old = make_chunk(
        "refund-v2", "Annual plans can be refunded within 14 days of purchase.", status="deprecated"
    )
    conflicts = detect_conflicts(query, scored(current, old))
    assert [(c.quantity, c.resolution) for c in conflicts] == [("duration", "superseded")]


def test_same_document_tiers_not_conflict() -> None:
    query = "What is the uptime commitment?"
    pro = make_chunk("sla", "Pro plan uptime is 99.9% per month.", chunk_id="c0")
    enterprise = make_chunk("sla", "Enterprise plan uptime is 99.95% per month.", chunk_id="c1")
    assert detect_conflicts(query, scored(pro, enterprise)) == []


def test_unrelated_plan_sentence_not_conflict() -> None:
    query = "How much does the Starter plan cost per user per month?"
    assert detect_conflicts(query, scored(_pricing(), _memo())) == []


def test_overlapping_values_not_conflict() -> None:
    query = "How long do customers have to request a refund?"
    sop = make_chunk(
        "refund-sop",
        "Refunds are processed within 5-7 business days for requests made within 30 days.",
    )
    policy = make_chunk("refund-policy", "Customers must request a refund within 30 days.")
    assert detect_conflicts(query, scored(sop, policy)) == []


def test_weakly_related_sentence_is_ignored() -> None:
    query = "What is the meal allowance when travelling?"
    expense = make_chunk("expense", "The meal allowance when travelling is $75 per day.")
    pricing = _pricing()
    assert detect_conflicts(query, scored(expense, pricing)) == []
