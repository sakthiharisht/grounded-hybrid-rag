from grounded_rag.text import (
    content_terms,
    identifiers,
    idf,
    numbers,
    quantities,
    split_sentences,
    tokenize,
    weighted_coverage,
)


def test_tokenize_keeps_identifier_and_parts() -> None:
    tokens = tokenize("What does BIL-4012 mean?")
    assert "bil-4012" in tokens
    assert "bil" in tokens
    assert "4012" in tokens


def test_tokenize_stems_plurals_only() -> None:
    assert tokenize("refunds policies class") == ["refund", "policy", "class"]
    assert tokenize("refunds", stem=False) == ["refunds"]


def test_content_terms_drop_stopwords_and_dedupe() -> None:
    assert content_terms("What is the refund window for the refund?") == ["refund", "window"]


def test_identifiers_and_numbers() -> None:
    assert identifiers("Errors BIL-4012 and auth-1003 differ") == {"BIL-4012", "AUTH-1003"}
    assert numbers("Costs $1,250.50 or 99.9% within 30 days") == {"1250.50", "99.9", "30"}


def test_quantities_extracts_money_percent_duration() -> None:
    found = quantities("$49 per user, 99.95% uptime, within 30 days or 4 business hours")
    assert found["money"] == {"$49"}
    assert found["percent"] == {"99.95%"}
    assert found["duration"] == {"30 day", "4 business hour"}


def test_split_sentences_keeps_decimals() -> None:
    assert split_sentences("Uptime is 99.9%. Credits apply.\nCode: BIL-4012.") == [
        "Uptime is 99.9%.",
        "Credits apply.",
        "Code: BIL-4012.",
    ]


def test_weighted_coverage_empty_query_is_zero() -> None:
    assert weighted_coverage([], {"refund"}, {}) == 0.0


def test_idf_weights_rare_terms_higher_and_coverage_uses_them() -> None:
    term_sets = [{"plan", "pro"}, {"plan", "starter"}, {"plan"}]
    weights = idf(["plan", "starter"], term_sets)
    assert weights["starter"] > weights["plan"]
    full = weighted_coverage(["plan", "starter"], {"plan", "starter"}, weights)
    partial = weighted_coverage(["plan", "starter"], {"plan"}, weights)
    assert full == 1.0
    assert 0.0 < partial < 0.5
