"""Minimal client for any OpenAI-compatible chat endpoint (Groq, Gemini's
OpenAI endpoint, OpenRouter, a local Ollama, ...). Stdlib only."""
from __future__ import annotations

import json
import logging
import re
import time
import urllib.error
import urllib.request

from .config import Settings

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    pass


def parse_json(text: str) -> dict:
    # some models wrap JSON in ```json fences or add a sentence before it
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise LLMError(f"no JSON object in model output: {text[:120]!r}")
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise LLMError(f"bad JSON from model: {exc}") from exc


class LLMClient:
    def __init__(self, settings: Settings):
        if not settings.api_base:
            raise LLMError("SUPPORT_API_BASE is not set")
        self.settings = settings

    def chat(self, messages: list[dict]) -> str:
        payload = {
            "model": self.settings.model,
            "messages": messages,
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }
        req = urllib.request.Request(
            self.settings.api_base.rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.settings.api_key}",
            },
        )
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=self.settings.timeout) as resp:
                    return json.load(resp)["choices"][0]["message"]["content"]
            except urllib.error.HTTPError as exc:
                if exc.code != 429 and exc.code < 500:
                    raise LLMError(f"HTTP {exc.code}") from exc
                log.warning("LLM returned %s, retrying", exc.code)
            except (urllib.error.URLError, TimeoutError, KeyError) as exc:
                log.warning("LLM request failed (%s), retrying", exc)
            time.sleep(2 ** attempt)
        raise LLMError("LLM unavailable after 3 attempts")

    def complete_json(self, system: str, user: str) -> dict:
        return parse_json(self.chat([{"role": "system", "content": system}, {"role": "user", "content": user}]))
