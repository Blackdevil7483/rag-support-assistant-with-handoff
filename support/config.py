from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def load_dotenv(path: str | Path = ".env") -> None:
    """Tiny .env reader so we don't need python-dotenv. Real env vars win."""
    path = Path(path)
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


@dataclass
class Settings:
    docs_dir: str = "sample-docs"
    db_path: str = "handoffs.db"
    api_base: str = ""
    api_key: str = ""
    model: str = "llama-3.1-8b-instant"
    timeout: float = 30.0
    top_k: int = 4
    # "bm25" (default) or "hybrid". Hybrid embeds with SUPPORT_EMBED_MODEL on
    # the same OpenAI-compatible API as the chat model.
    search: str = "bm25"
    embed_model: str = ""
    # with a model, a strong vector match can pass the retrieval gate on its own
    min_dense: float = 0.6
    # retrieval gate: below either of these we don't even try to answer
    min_score: float = 3.0
    min_coverage: float = 0.34
    # without a model nothing can say "the docs don't cover this", so be stricter
    extractive_min_coverage: float = 0.6
    # hand off after this many unanswered questions in one conversation
    max_misses: int = 2
    webhook_url: str = ""
    telegram_token: str = ""
    telegram_chat_id: str = ""
    support_hours: str = "Monday to Friday, 9:00 to 17:00 CET"

    @classmethod
    def from_env(cls, dotenv: bool = True) -> "Settings":
        if dotenv:
            load_dotenv()
        env = os.environ.get
        s = cls()
        s.docs_dir = env("SUPPORT_DOCS", s.docs_dir)
        s.db_path = env("SUPPORT_DB", s.db_path)
        s.api_base = env("SUPPORT_API_BASE", "")
        s.api_key = env("SUPPORT_API_KEY", "")
        s.model = env("SUPPORT_MODEL", s.model)
        s.search = env("SUPPORT_SEARCH", s.search).lower()
        s.embed_model = env("SUPPORT_EMBED_MODEL", "")
        if env("SUPPORT_MIN_DENSE"):
            s.min_dense = float(env("SUPPORT_MIN_DENSE"))
        s.webhook_url = env("HANDOFF_WEBHOOK_URL", "")
        s.telegram_token = env("TELEGRAM_BOT_TOKEN", "")
        s.telegram_chat_id = env("TELEGRAM_CHAT_ID", "")
        if env("SUPPORT_MIN_SCORE"):
            s.min_score = float(env("SUPPORT_MIN_SCORE"))
        return s

    @property
    def llm_enabled(self) -> bool:
        return bool(self.api_base)
