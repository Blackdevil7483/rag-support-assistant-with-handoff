import json

from support.assistant import Assistant
from support.config import Settings
from support.docs import load_docs
from support.embed import APIEmbedder, cosine
from support.handoff import HandoffQueue
from support.search import Index, one_edit_apart

from .conftest import ROOT, FakeLLM

LOGO_QUESTION = "what file types work for my logo"
LOGO_SECTION = "troubleshooting.md#the-pdf-looks-wrong"


class FakeEmbedder:
    """Puts anything about logos/image formats on one axis and everything else
    on another, which is roughly what a real embedding model does with them."""

    def _vec(self, text):
        t = text.lower()
        on_topic = any(w in t for w in ("logo", "png", "image format"))
        return {0: 1.0, 1: 0.1} if on_topic else {0: 0.05, 1: 1.0}

    def fit(self, texts):
        return [self._vec(t) for t in texts]

    def embed(self, text):
        return self._vec(text)


def chunks():
    return load_docs(ROOT / "sample-docs")


def test_one_edit_apart():
    assert one_edit_apart("refnd", "refund")
    assert one_edit_apart("autentication", "authentication")
    assert one_edit_apart("recieve", "receive")  # swapped letters
    assert not one_edit_apart("weather", "whether")
    assert not one_edit_apart("refund", "refund")


def test_typos_are_fixed_but_real_words_are_left_alone():
    index = Index(chunks())
    assert index.fix_typos("How do I get a refnd?") == "How do I get a refund?"
    assert index.fix_typos("What's the weather in Berlin?") == "What's the weather in Berlin?"
    assert index.fix_typos("Is there an app for iPhone?") == "Is there an app for iPhone?"


def test_typo_question_now_finds_its_section():
    hits = Index(chunks()).search("How do I delet my acount", 1)
    assert hits[0].chunk.id == "account-and-security.md#deleting-your-account"


def test_hybrid_lifts_the_section_bm25_ranks_low():
    bm25 = Index(chunks()).search(LOGO_QUESTION, 4)
    hybrid = Index(chunks(), embedder=FakeEmbedder()).search(LOGO_QUESTION, 4)
    assert hybrid[0].chunk.id == LOGO_SECTION
    assert hybrid[0].dense > 0 and bm25[0].dense == 0  # keyword-only search has no vector score
    # unrelated sections below the floor aren't dragged in by vectors alone
    assert all(h.score > 0 or h.dense >= 0.3 for h in hybrid)


def test_vector_only_match_needs_a_model_to_answer(settings):
    settings.search = "hybrid"
    question = "which image formats are allowed"  # no word shared with the section
    no_model = Assistant(settings, HandoffQueue(":memory:"))
    no_model.index = Index(chunks(), embedder=FakeEmbedder())
    # BM25 alone never finds it; with vectors it makes the shortlist the model reads
    assert LOGO_SECTION not in [h.chunk.id for h in Index(chunks()).search(question, 4)]
    ids = [h.chunk.id for h in no_model.index.search(question, 4)]
    assert LOGO_SECTION in ids
    assert no_model.ask(question).engine != "extractive"

    llm = FakeLLM({"found": True, "answer": "PNG or SVG, at most 2 MB.", "sources": [ids.index(LOGO_SECTION) + 1]})
    with_model = Assistant(settings, HandoffQueue(":memory:"), llm=llm)
    with_model.index = Index(chunks(), embedder=FakeEmbedder())
    reply = with_model.ask(question)
    assert reply.engine == "llm"
    assert reply.sources[0].id == LOGO_SECTION


def test_hybrid_without_embedding_model_falls_back_to_bm25():
    s = Settings(docs_dir=str(ROOT / "sample-docs"), db_path=":memory:", search="hybrid")
    assert Assistant(s, HandoffQueue(":memory:")).index.embedder is None


def test_api_embedder_caches_doc_vectors(tmp_path, monkeypatch):
    calls = []

    def fake_call(self, texts):
        calls.append(list(texts))
        return [[float(len(t)), 1.0] for t in texts]

    monkeypatch.setattr(APIEmbedder, "_call", fake_call)
    cache = tmp_path / "cache.json"
    first = APIEmbedder("http://x/v1", "k", "m", cache_path=cache)
    first.fit(["a", "bb"])
    assert calls == [["a", "bb"]] and json.loads(cache.read_text())

    second = APIEmbedder("http://x/v1", "k", "m", cache_path=cache)
    vectors = second.fit(["a", "bb"])
    assert calls == [["a", "bb"]]  # nothing re-embedded
    assert cosine(vectors[0], {0: 1.0, 1: 1.0}) > 0.99
