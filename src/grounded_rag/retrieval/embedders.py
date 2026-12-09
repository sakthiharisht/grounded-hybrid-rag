"""Dense embedders: a deterministic hashing embedder for CI and a local bge-small via fastembed."""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Sequence
from functools import lru_cache
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from grounded_rag.text import content_tokens

Vector = NDArray[np.float32]
DEFAULT_FASTEMBED_MODEL = "BAAI/bge-small-en-v1.5"


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> Vector: ...

    def embed_query(self, text: str) -> Vector: ...


def _normalise_rows(matrix: Vector) -> Vector:
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms > 0)


@lru_cache(maxsize=1 << 16)
def _slot(feature: str, dim: int) -> tuple[int, float]:
    digest = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "little")
    return digest % dim, 1.0 if digest >> 63 else -1.0


class HashingEmbedder:
    """Feature-hashed word and character n-grams.

    Stable across processes and machines, needs no download, and gives surface-level
    similarity only. It is the CI stand-in, not a semantic model.
    """

    name = "mock-hash-384"
    dim = 384

    def _embed(self, text: str) -> Vector:
        features: Counter[str] = Counter()
        for token in content_tokens(text):
            features["w:" + token] += 1
            padded = f"<{token}>"
            for n in (3, 4, 5):
                features.update(f"{n}:{padded[i : i + n]}" for i in range(len(padded) - n + 1))
        vector = np.zeros(self.dim, dtype=np.float32)
        for feature, count in features.items():
            index, sign = _slot(feature, self.dim)
            vector[index] += sign * (1.0 + math.log(count))
        return vector

    def embed_documents(self, texts: Sequence[str]) -> Vector:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _normalise_rows(np.stack([self._embed(t) for t in texts]))

    def embed_query(self, text: str) -> Vector:
        return _normalise_rows(self._embed(text))


class FastEmbedEmbedder:
    """Local ONNX embedding model (default bge-small-en-v1.5, 384-d). Downloads once."""

    def __init__(self, model: str = DEFAULT_FASTEMBED_MODEL) -> None:
        from fastembed import TextEmbedding

        self.name = f"fastembed:{model}"
        self._model = TextEmbedding(model_name=model)
        self.dim = int(self.embed_query("dimension probe").shape[0])

    def embed_documents(self, texts: Sequence[str]) -> Vector:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        rows = list(self._model.passage_embed(list(texts)))
        return _normalise_rows(np.asarray(rows, dtype=np.float32))

    def embed_query(self, text: str) -> Vector:
        row = next(iter(self._model.query_embed(text)))
        return _normalise_rows(np.asarray(row, dtype=np.float32))


def make_embedder(kind: str, model: str = DEFAULT_FASTEMBED_MODEL) -> Embedder:
    if kind == "mock":
        return HashingEmbedder()
    if kind == "fastembed":
        return FastEmbedEmbedder(model)
    raise ValueError(f"unknown embedder {kind!r}; expected 'mock' or 'fastembed'")
