"""BM25 keyword search over doc sections.

For a few hundred support articles BM25 is hard to beat: no embedding model
to download or pay for, deterministic results, and it handles exact product
terms ("SEPA", "2FA", "QuickBooks") better than most small embedding models.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .docs import Chunk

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


class Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.4, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        # headings count twice: they're the best summary of what a section is about
        self.docs = [tokenize(f"{c.title} {c.heading} {c.heading} {c.text}") for c in chunks]
        self.tfs = [Counter(d) for d in self.docs]
        self.avgdl = sum(map(len, self.docs)) / len(self.docs)
        df = Counter(t for d in self.docs for t in set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int = 4) -> list[Hit]:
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
        return hits[:k]
