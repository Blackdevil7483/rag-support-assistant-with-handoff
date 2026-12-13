"""BM25 keyword search over doc sections, optionally fused with vectors.

For a few hundred support articles BM25 is hard to beat: no embedding model
to download or pay for, deterministic results, and it handles exact product
terms ("SEPA", "2FA", "QuickBooks") better than most small embedding models.

With an embedder, search becomes hybrid: BM25 and vector similarity each rank
the sections, and the two rankings are merged with reciprocal rank fusion.
BM25 still decides what's an exact-term match; vectors rescue typos and
paraphrases that share no words with the docs.
"""
from __future__ import annotations

import difflib
import math
import re
from collections import Counter
from dataclasses import dataclass

from .docs import Chunk
from .embed import cosine

STOPWORDS = set(
    """a an and are as at be but by can could do does did for from has have how i if in into is it its
    me my of on or our so than that the their them then there these they this to too us was we were
    what when where which who why will with would you your yours can't cannot don't i'm i've get got
    please hi hello thanks thank need want use ledgerly much many able any some there's support supports supported
    happen happens happened say says said never still tell know someone something way thing go going""".split()
)

# a handful of support-specific synonyms; cheap and surprisingly effective
SYNONYMS = {
    "2fa": ["two-factor", "authentication"],
    "mfa": ["two-factor", "authentication"],
    "cancel": ["cancelling", "cancel"],
    "price": ["pricing", "plans"],
    "cost": ["pricing", "price"],
    "much": ["price", "month"],  # "how much is ..."
    "expensive": ["price"],
    "money": ["refund"],
    "login": ["sign"],
    "log": ["sign"],
    "pay": ["payment"],
    "paypal": ["payment", "methods"],
    "delete": ["deleting", "deletion"],
    "integrate": ["integration"],
    "connect": ["integration"],
    "dollar": ["currency"],
    "dollars": ["currency"],
    "usd": ["currency"],
    "eur": ["currency"],
    "euro": ["currency"],
    "pound": ["currency"],
}


def one_edit_apart(a: str, b: str) -> bool:
    """True if b is a with one letter added, dropped, changed or two swapped."""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        diff = [i for i in range(len(a)) if a[i] != b[i]]
        return len(diff) == 1 or (len(diff) == 2 and diff[1] == diff[0] + 1 and a[diff[0]] == b[diff[1]] and a[diff[1]] == b[diff[0]])
    short, long_ = sorted((a, b), key=len)
    i = next((i for i in range(len(short)) if short[i] != long_[i]), len(short))
    return short[i:] == long_[i + 1 :]


def stem(word: str) -> str:
    # crude, but consistent: delete/deleting/deleted -> delet
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)]
            break
    if word.endswith("e") and len(word) > 4:
        word = word[:-1]
    return word


def tokenize(text: str, expand: bool = False) -> list[str]:
    words = re.findall(r"[a-z0-9][a-z0-9\-']*", text.lower())
    out = []
    for w in words:
        w = w.strip("-'")
        if not w or w in STOPWORDS:
            continue
        out.append(stem(w))
        if expand:
            out.extend(stem(s) for s in SYNONYMS.get(w, []))
    return out


@dataclass
class Hit:
    chunk: Chunk
    score: float
    coverage: float  # share of the query's terms found in this chunk
    dense: float = 0.0  # vector similarity, 0 when search is keyword-only


class Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.4, b: float = 0.75, embedder=None, dense_floor: float = 0.3):
        self.chunks = chunks
        self.embedder = embedder
        # a vector-only match below this is noise: every text is a bit similar to every other
        self.dense_floor = dense_floor
        # raw doc words by stem, for fixing typos in questions ("refnd" -> "refund")
        self.vocab = sorted({w for c in chunks for w in re.findall(r"[a-z]{4,}", f"{c.heading} {c.text}".lower())})
        self.vectors = embedder.fit([f"{c.heading}. {c.text}" for c in chunks]) if embedder else None
        self.k1, self.b = k1, b
        # headings count twice: they're the best summary of what a section is about
        self.docs = [tokenize(f"{c.title} {c.heading} {c.heading} {c.text}") for c in chunks]
        self.tfs = [Counter(d) for d in self.docs]
        self.avgdl = sum(map(len, self.docs)) / len(self.docs)
        df = Counter(t for d in self.docs for t in set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int = 4) -> list[Hit]:
        hits = self._bm25(query)
        if not self.embedder:
            return hits[:k]
        return self._fuse(query, hits)[:k]

    def _fuse(self, query: str, bm25_hits: list[Hit], rrf_k: int = 60) -> list[Hit]:
        qvec = self.embedder.embed(query)
        sims = {c.id: cosine(qvec, v) for c, v in zip(self.chunks, self.vectors)}
        by_id = {h.chunk.id: h for h in bm25_hits}
        for chunk in self.chunks:
            if chunk.id not in by_id and sims[chunk.id] >= self.dense_floor:
                by_id[chunk.id] = Hit(chunk, 0.0, 0.0)
        for h in by_id.values():
            h.dense = sims[h.chunk.id]
        if not by_id:
            return []
        bm25_rank = {h.chunk.id: i for i, h in enumerate(bm25_hits)}
        dense_order = sorted(by_id.values(), key=lambda h: h.dense, reverse=True)
        dense_rank = {h.chunk.id: i for i, h in enumerate(dense_order)}
        missing = len(by_id)  # not found by BM25 = ranked after everything it found

        def rrf(h: Hit) -> float:
            return 1 / (rrf_k + bm25_rank.get(h.chunk.id, missing)) + 1 / (rrf_k + dense_rank[h.chunk.id])

        return sorted(by_id.values(), key=rrf, reverse=True)

    def fix_typos(self, query: str) -> str:
        """Swap words the docs never use for a spelling the docs do use, when the
        two are one keystroke apart. "weather" vs "whether" is two apart and
        stays as typed, so off-topic questions don't sneak into the docs."""
        known = set(self.idf)

        def fix(m: re.Match) -> str:
            word = m.group(0)
            low = word.lower()
            if len(low) < 4 or low in STOPWORDS or low in SYNONYMS or stem(low) in known:
                return word
            # people rarely get the first letter wrong; "iphone" -> "phone" is not a typo fix
            close = [
                w for w in difflib.get_close_matches(low, self.vocab, n=3, cutoff=0.8)
                if w[0] == low[0] and one_edit_apart(low, w)
            ]
            return close[0] if close else word

        return re.sub(r"[A-Za-z]+", fix, query)

    def _bm25(self, query: str) -> list[Hit]:
        query = self.fix_typos(query)
        terms = tokenize(query, expand=True)
        base_terms = set(tokenize(query))
        # a query word counts as covered if one of its synonyms is in the section
        expansions = {stem(w): [stem(x) for x in SYNONYMS[w]] for w in re.findall(r"[a-z0-9]+", query.lower()) if w in SYNONYMS}
        if not terms:
            return []
        hits = []
        for chunk, tf, doc in zip(self.chunks, self.tfs, self.docs):
            score = 0.0
            for t in terms:
                f = tf.get(t)
                if not f:
                    continue
                norm = f + self.k1 * (1 - self.b + self.b * len(doc) / self.avgdl)
                score += self.idf[t] * f * (self.k1 + 1) / norm
            if score > 0:
                covered = sum(1 for t in base_terms if t in tf or any(s in tf for s in expansions.get(t, ())))
                hits.append(Hit(chunk, score, covered / max(1, len(base_terms))))
        # BM25 alone favours short sections that repeat one word; a section
        # that matches more of the question should win a close race
        hits.sort(key=lambda h: h.score * (0.5 + h.coverage), reverse=True)
        return hits
