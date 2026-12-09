import pytest
from support import build_engine, small_corpus

from grounded_rag.engine import EngineConfig
from grounded_rag.generation.generators import Generation
from grounded_rag.models import AccessDeniedError, Principal, ScoredChunk

EMPLOYEE = Principal(tenant_id="acme", roles=frozenset({"employee"}))
FINANCE = Principal(tenant_id="acme", roles=frozenset({"employee", "finance"}))
REFUND_Q = "What is the refund window for annual plans?"


def test_full_mode_answers_with_valid_citations() -> None:
    response = build_engine(small_corpus()).answer(REFUND_Q, EMPLOYEE)
    assert response.status == "ANSWERED"
    assert response.answer is not None
    assert "30 days" in response.answer
    assert "14 days" not in response.answer
    assert {c.doc_id for c in response.citations} == {"refund-policy-v3"}
    assert response.verification is not None
    assert response.verification.faithfulness == 1.0
    for stage in ("retrieval_ms", "rerank_ms", "generation_ms", "verification_ms"):
        assert response.timings_ms[stage] >= 0.0


def test_full_mode_abstains_on_acl_trap_without_leaking() -> None:
    engine = build_engine(small_corpus())
    question = "What is the FY26 gross margin target?"
    result = engine.run(question, EMPLOYEE)
    assert result.response.status == "ABSTAINED"
    assert result.response.abstain_reason == "low_evidence"
    assert all(h.chunk.meta.doc_id != "fy26-margin-targets" for h in result.ranked)
    assert "78" not in " ".join(result.response.clarifying_questions)

    allowed = engine.answer(question, FINANCE)
    assert allowed.status == "ANSWERED"
    assert allowed.answer is not None
    assert "78%" in allowed.answer


def test_dense_mode_never_abstains_but_full_mode_does() -> None:
    question = "What is the parental leave policy?"
    dense = build_engine(small_corpus(), mode="dense").answer(question, EMPLOYEE)
    assert dense.status == "ANSWERED"
    assert dense.verification is not None
    full = build_engine(small_corpus()).answer(question, EMPLOYEE)
    assert full.status == "ABSTAINED"


class _Hallucinator:
    def generate(self, question: str, passages: list[ScoredChunk]) -> Generation:
        cite = passages[0].chunk.citation
        return Generation(f"Refunds are instant for every customer [{cite}].", 10, 5, 0.0, "stub")


def test_unsupported_generation_becomes_abstained() -> None:
    engine = build_engine(small_corpus(), generator=_Hallucinator())
    response = engine.answer(REFUND_Q, EMPLOYEE)
    assert response.status == "ABSTAINED"
    assert response.abstain_reason == "unsupported"
    assert response.answer is None
    assert response.verification is not None
    assert response.verification.unsupported_claims


def test_engine_rejects_missing_principal() -> None:
    nobody = Principal.model_construct(tenant_id="acme", roles=frozenset())
    with pytest.raises(AccessDeniedError):
        build_engine(small_corpus()).answer(REFUND_Q, nobody)


@pytest.mark.parametrize("threshold", [0.0, -0.1, 1.2, float("nan")])
def test_engine_config_rejects_thresholds_that_disable_abstention(threshold: float) -> None:
    with pytest.raises(ValueError, match="abstain_threshold"):
        EngineConfig(abstain_threshold=threshold)


@pytest.mark.parametrize("field", ["candidate_k", "top_k"])
def test_engine_config_rejects_non_positive_k(field: str) -> None:
    with pytest.raises(ValueError, match=field):
        EngineConfig(abstain_threshold=0.4, **{field: 0})  # type: ignore[arg-type]


class _HalfRight:
    def generate(self, question: str, passages: list[ScoredChunk]) -> Generation:
        cite = passages[0].chunk.citation
        text = (
            f"Annual plans may request a full refund within 30 days of the invoice date [{cite}]. "
            f"Refunds are instant for everyone [{cite}]."
        )
        return Generation(text, 10, 5, 0.0, "stub")


def test_removed_claims_are_flagged_in_warnings() -> None:
    response = build_engine(small_corpus(), generator=_HalfRight()).answer(REFUND_Q, EMPLOYEE)
    assert response.status == "ANSWERED"
    assert any("removed" in w for w in response.warnings)


def test_baseline_modes_say_they_are_unguarded() -> None:
    response = build_engine(small_corpus(), mode="dense").answer(REFUND_Q, EMPLOYEE)
    assert any("baseline" in w for w in response.warnings)


def test_string_roles_from_model_construct_fail_closed() -> None:
    sneaky = Principal.model_construct(tenant_id="acme", roles="admin")  # type: ignore[arg-type]
    with pytest.raises(AccessDeniedError):
        build_engine(small_corpus()).answer(REFUND_Q, sneaky)


def test_engine_refuses_an_index_built_by_another_embedder() -> None:
    from grounded_rag.engine import GroundedQAEngine
    from grounded_rag.generation.generators import MockGenerator
    from grounded_rag.retrieval.store import EmbedderMismatchError

    store = build_engine(small_corpus()).store

    class _OtherEmbedder:
        name = "fastembed:BAAI/bge-small-en-v1.5"
        dim = 384

    with pytest.raises(EmbedderMismatchError):
        GroundedQAEngine(store, _OtherEmbedder(), MockGenerator(), EngineConfig(0.4))  # type: ignore[arg-type]
