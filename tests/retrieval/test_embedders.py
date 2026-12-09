import numpy as np
import pytest

from grounded_rag.retrieval.embedders import HashingEmbedder, make_embedder


def test_hashing_is_deterministic_and_normalised() -> None:
    embedder = HashingEmbedder()
    first = embedder.embed_documents(["Refund window is 30 days"])
    second = HashingEmbedder().embed_documents(["Refund window is 30 days"])
    assert first.shape == (1, embedder.dim) == (1, 384)
    assert first.dtype == np.float32
    np.testing.assert_array_equal(first, second)
    assert np.isclose(np.linalg.norm(first[0]), 1.0)
    assert embedder.embed_query("refund window").shape == (384,)


def test_hashing_similar_texts_score_higher() -> None:
    embedder = HashingEmbedder()
    query = embedder.embed_query("refund window for annual plans")
    docs = embedder.embed_documents(
        [
            "Annual plans can request a refund within 30 days.",
            "Webhooks are retried with exponential backoff.",
        ]
    )
    similarities = docs @ query
    assert similarities[0] > similarities[1]


def test_hashing_empty_text_is_zero_vector_not_nan() -> None:
    vector = HashingEmbedder().embed_query("the")
    assert not np.isnan(vector).any()
    assert HashingEmbedder().embed_documents([]).shape == (0, 384)


def test_make_embedder_unknown_kind_raises() -> None:
    assert make_embedder("mock").name == "mock-hash-384"
    with pytest.raises(ValueError, match="unknown embedder"):
        make_embedder("nope")


def test_fastembed_embedder_matches_dimension() -> None:
    pytest.importorskip("fastembed")
    embedder = make_embedder("fastembed")
    vectors = embedder.embed_documents(["Refunds within 30 days."])
    assert vectors.shape == (1, embedder.dim) == (1, 384)
    assert np.isclose(np.linalg.norm(embedder.embed_query("refund window")), 1.0, atol=1e-4)
