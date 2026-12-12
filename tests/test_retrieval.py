from support.docs import chunk_markdown, load_docs
from support.search import Index, stem, tokenize

DOC = """# Billing

Intro line.

## Refunds

Annual plans can be refunded within 30 days.

## Refunds

A second section with the same heading.
"""


def test_chunks_follow_headings_and_ids_are_unique():
    chunks = chunk_markdown("billing.md", DOC)
    assert [c.heading for c in chunks] == ["Billing", "Refunds", "Refunds"]
    assert len({c.id for c in chunks}) == 3
    assert chunks[1].id == "billing.md#refunds"
    assert chunks[1].label == "Billing › Refunds"


def test_long_sections_are_split():
    body = "\n\n".join(" ".join(["word"] * 100) for _ in range(5))
    chunks = chunk_markdown("long.md", f"# Long\n\n## Part\n\n{body}")
    assert len(chunks) > 1
    assert all(len(c.text.split()) <= 220 for c in chunks)


def test_sample_docs_load_and_skip_readme(settings):
    chunks = load_docs(settings.docs_dir)
    assert len(chunks) > 20
    assert not any(c.doc.lower() == "readme.md" for c in chunks)


def test_stemming_is_consistent():
    assert stem("delete") == stem("deleting") == stem("deleted")
    assert stem("invoices") == stem("invoice")


def test_synonyms_expand_query_only():
    assert "two-factor" in tokenize("how do I enable 2fa", expand=True)
    assert "two-factor" not in tokenize("how do I enable 2fa")


def test_search_finds_the_right_section(settings):
    index = Index(load_docs(settings.docs_dir))
    cases = {
        "how long is the password reset link valid": "account-and-security.md#resetting-your-password",
        "which payment methods do you accept": "billing-and-refunds.md#payment-methods",
        "api rate limit": "data-and-integrations.md#api",
    }
    for query, expected in cases.items():
        assert index.search(query)[0].chunk.id == expected, query


def test_unrelated_query_has_no_hits(settings):
    index = Index(load_docs(settings.docs_dir))
    assert index.search("weather in berlin tomorrow") == []
