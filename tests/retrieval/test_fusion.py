from datetime import date

from support import make_chunk

from grounded_rag.models import ScoredChunk
from grounded_rag.retrieval.fusion import apply_version_weights, rrf_fuse

AS_OF = date(2026, 12, 1)


def test_rrf_rewards_agreement() -> None:
    a, b, c, d = (make_chunk(x, f"text {x}") for x in ("a", "b", "c", "d"))
    lexical = [ScoredChunk(a, 9.0), ScoredChunk(b, 5.0), ScoredChunk(c, 1.0)]
    dense = [ScoredChunk(b, 0.9), ScoredChunk(d, 0.8), ScoredChunk(a, 0.7)]
    fused = rrf_fuse([lexical, dense], k=60)
    assert [h.chunk.doc_id for h in fused] == ["b", "a", "d", "c"]
    assert fused[0].score == 1 / 62 + 1 / 61


def test_deprecated_is_demoted_below_equal_active() -> None:
    old = make_chunk("refund-v2", "Refunds within 14 days.", status="deprecated")
    new = make_chunk("refund-v3", "Refunds within 30 days.")
    weighted = apply_version_weights([ScoredChunk(old, 1.0), ScoredChunk(new, 1.0)], as_of=AS_OF)
    assert [h.chunk.doc_id for h in weighted] == ["refund-v3", "refund-v2"]
    assert weighted[1].score == weighted[0].score * 0.5


def test_recency_weight_prefers_newer_but_has_a_floor() -> None:
    ancient = make_chunk("old", "Policy text.", effective=date(2010, 1, 1))
    recent = make_chunk("new", "Policy text.", effective=date(2026, 11, 1))
    weighted = apply_version_weights(
        [ScoredChunk(ancient, 1.0), ScoredChunk(recent, 1.0)], as_of=AS_OF
    )
    assert [h.chunk.doc_id for h in weighted] == ["new", "old"]
    assert weighted[1].score == 0.8
