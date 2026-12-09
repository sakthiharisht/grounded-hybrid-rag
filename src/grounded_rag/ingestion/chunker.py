"""Structure-aware chunking: sections stay intact, long ones split on paragraph then sentence."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence

from grounded_rag.ingestion.loaders import RawDocument
from grounded_rag.models import Chunk, DocumentMeta
from grounded_rag.text import split_sentences

DEFAULT_MAX_WORDS = 160


def _word_count(text: str) -> int:
    return len(text.split())


def _split_long(paragraph: str, max_words: int) -> list[str]:
    pieces: list[str] = []
    current: list[str] = []
    for sentence in split_sentences(paragraph):
        words = sentence.split()
        while len(words) > max_words:  # a single run-on sentence: hard split on words
            pieces.append(" ".join(words[:max_words]))
            words = words[max_words:]
        if current and _word_count(" ".join(current)) + len(words) > max_words:
            pieces.append(" ".join(current))
            current = []
        current.append(" ".join(words))
    if current:
        pieces.append(" ".join(current))
    return pieces


def _pack(body: str, max_words: int) -> list[str]:
    pieces: list[str] = []
    for paragraph in re.split(r"\n\s*\n", body.strip()):
        paragraph = paragraph.strip()
        if paragraph:
            fits = _word_count(paragraph) <= max_words
            pieces.extend([paragraph] if fits else _split_long(paragraph, max_words))

    packed: list[str] = []
    current: list[str] = []
    count = 0
    for piece in pieces:
        n = _word_count(piece)
        if current and count + n > max_words:
            packed.append("\n\n".join(current))
            current, count = [], 0
        current.append(piece)
        count += n
    if current:
        packed.append("\n\n".join(current))
    return packed


def chunk_document(doc: RawDocument, max_words: int = DEFAULT_MAX_WORDS) -> list[Chunk]:
    if max_words < 1:
        raise ValueError(f"max_words must be at least 1, got {max_words}")
    chunks: list[Chunk] = []
    for section in doc.sections:
        for text in _pack(section.body, max_words):
            chunks.append(
                Chunk(doc.meta.doc_id, f"c{len(chunks)}", section.heading_path, text, doc.meta)
            )
    return chunks


def document_hash(meta: DocumentMeta, chunks: Sequence[Chunk]) -> str:
    """Stable hash of metadata plus chunk content; a changed hash means re-index."""
    payload = {
        "meta": meta.model_dump(mode="json"),
        "chunks": [[c.chunk_id, list(c.heading_path), c.text] for c in chunks],
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
