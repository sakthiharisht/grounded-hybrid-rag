"""Deterministic text helpers: tokens, sentences, identifiers and quantities."""

from __future__ import annotations

import math
import re
from collections.abc import Collection, Mapping, Sequence

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_./][a-z0-9]+)*")
_PART_SPLIT_RE = re.compile(r"[-_./]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?\]])\s+(?=[A-Z0-9\"'(])|\n+")
_IDENTIFIER_RE = re.compile(r"\b[A-Za-z]{2,6}-\d{3,}\b")
_NUMBER_RE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")
_MONEY_RE = re.compile(r"(?:\$|\bUSD\s?)(\d+(?:,\d{3})*(?:\.\d+)?)")
_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s?%")
_RANGE = r"\s*(?:-|\u2013|to)\s*"
_DURATION_RE = re.compile(
    r"\b(\d+(?:\.\d+)?(?:" + _RANGE + r"\d+(?:\.\d+)?)?)\s+"
    r"(?:(business|calendar|working)\s+)?(minute|hour|day|week|month|year)s?\b",
    re.IGNORECASE,
)

STOPWORDS = frozenset(
    """
    a about after all also am an and any are as at be been before being both but by can
    could did do does doing done during each either for from get gets got had has have
    having he her here him his how i if in into is it its just know me might more most
    much must my need no nor not now of on once only or other our out over per please
    same shall she should so some such tell than that the their them then there these
    they this those through to too under until up us very was we were what when where
    which while who whom why will with would yes yet you your
    """.split()  # noqa: SIM905
)


def _stem(token: str) -> str:
    """Plural-only stemming. Identifiers and numbers are never touched."""
    if len(token) <= 3 or not token.isalpha():
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def tokenize(text: str, *, stem: bool = True) -> list[str]:
    """Lowercase tokens. Compound tokens such as ``bil-4012`` also emit their parts."""
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text.lower()):
        token = match.group()
        tokens.append(token)
        parts = [p for p in _PART_SPLIT_RE.split(token) if p]
        if len(parts) > 1:
            tokens.extend(parts)
    return [_stem(t) for t in tokens] if stem else tokens


def content_tokens(text: str, *, stem: bool = True) -> list[str]:
    """Non-stopword tokens, duplicates kept (term frequency matters)."""
    tokens = (t for t in tokenize(text, stem=False) if t not in STOPWORDS)
    return [_stem(t) for t in tokens] if stem else list(tokens)


def content_terms(text: str, *, stem: bool = True) -> list[str]:
    """Distinct non-stopword tokens in first-seen order."""
    return list(dict.fromkeys(content_tokens(text, stem=stem)))


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s and s.strip()]


def identifiers(text: str) -> set[str]:
    """Codes such as ``BIL-4012``: exact strings a dense embedding tends to blur."""
    return {m.group().upper() for m in _IDENTIFIER_RE.finditer(text)}


def numbers(text: str) -> set[str]:
    return {m.group().replace(",", "") for m in _NUMBER_RE.finditer(text)}


def quantities(text: str) -> dict[str, set[str]]:
    """Money, percentages and durations, normalised so equal values compare equal."""
    found: dict[str, set[str]] = {}
    money = {"$" + m.group(1).replace(",", "") for m in _MONEY_RE.finditer(text)}
    percent = {m.group(1) + "%" for m in _PERCENT_RE.finditer(text)}
    duration = set()
    for m in _DURATION_RE.finditer(text):
        amount = re.sub(_RANGE, "-", m.group(1))
        qualifier = f"{m.group(2).lower()} " if m.group(2) else ""
        duration.add(f"{amount} {qualifier}{m.group(3).lower()}")
    for kind, values in (("money", money), ("percent", percent), ("duration", duration)):
        if values:
            found[kind] = values
    return found


def idf(query_terms: Sequence[str], term_sets: Sequence[Collection[str]]) -> dict[str, float]:
    """Smoothed IDF over a local collection; terms absent everywhere weigh the most."""
    n = len(term_sets)
    return {
        term: math.log((n + 1) / (sum(term in s for s in term_sets) + 0.5)) + 1.0
        for term in query_terms
    }


def weighted_coverage(
    query_terms: Sequence[str], terms: Collection[str], weights: Mapping[str, float]
) -> float:
    """Share of the query's IDF mass that ``terms`` covers, in [0, 1]."""
    total = sum(weights.get(t, 1.0) for t in query_terms)
    if total == 0:
        return 0.0
    return sum(weights.get(t, 1.0) for t in query_terms if t in terms) / total
