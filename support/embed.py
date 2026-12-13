"""Embeddings for the vector half of hybrid search.

Any OpenAI-compatible /embeddings endpoint works (Gemini's OpenAI endpoint,
OpenAI, a local Ollama with nomic-embed-text, ...). Doc vectors are cached on
disk, so the help articles are only embedded (and paid for) once.

I tried an offline fallback with character n-grams first. It scored typos and
paraphrases barely above unrelated questions, so it's gone: typos are handled
in search.py instead, and paraphrases need a real embedding model.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import urllib.error
import urllib.request
from pathlib import Path

log = logging.getLogger(__name__)

Vector = dict  # {index: value}, so cosine() also works on sparse vectors in tests


def cosine(a: Vector, b: Vector) -> float:
    if len(a) > len(b):
        a, b = b, a
    dot = sum(v * b.get(k, 0.0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


class EmbedError(RuntimeError):
    pass


class APIEmbedder:
    name = "api"

    def __init__(self, api_base: str, api_key: str, model: str, cache_path: str | Path = ".embed-cache.json", timeout: float = 30.0):
        self.url = api_base.rstrip("/") + "/embeddings"
        self.api_key, self.model, self.timeout = api_key, model, timeout
        self.cache_path = Path(cache_path)
        self.cache = json.loads(self.cache_path.read_text()) if self.cache_path.exists() else {}

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self.model}\n{text}".encode()).hexdigest()[:24]

    def _call(self, texts: list[str]) -> list[list[float]]:
        req = urllib.request.Request(
            self.url,
            data=json.dumps({"model": self.model, "input": texts}).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.load(resp)["data"]
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError) as exc:
            raise EmbedError(f"embedding request failed: {exc}") from exc
        return [row["embedding"] for row in sorted(data, key=lambda r: r["index"])]

    def fit(self, texts: list[str]) -> list[Vector]:
        missing = [t for t in texts if self._key(t) not in self.cache]
        for start in range(0, len(missing), 64):
            batch = missing[start : start + 64]
            for text, vec in zip(batch, self._call(batch)):
                self.cache[self._key(text)] = vec
        if missing:
            self.cache_path.write_text(json.dumps(self.cache))
        return [dict(enumerate(self.cache[self._key(t)])) for t in texts]

    def embed(self, text: str) -> Vector:
        return dict(enumerate(self._call([text])[0]))
