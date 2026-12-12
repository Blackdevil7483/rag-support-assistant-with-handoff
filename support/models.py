from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class Turn:
    role: str      # "customer" or "assistant"
    text: str
    at: str = field(default_factory=utcnow)


@dataclass
class Source:
    id: str
    label: str


@dataclass
class Handoff:
    ticket: str
    reason: str
    summary: str
    session_id: str
    created_at: str = field(default_factory=utcnow)


@dataclass
class Reply:
    text: str
    sources: list[Source] = field(default_factory=list)
    handoff: Handoff | None = None
    engine: str = ""          # "llm", "extractive", "guard", "handoff"
    session_id: str = ""

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "text": self.text,
            "sources": [s.__dict__ for s in self.sources],
            "handoff": self.handoff.__dict__ if self.handoff else None,
            "engine": self.engine,
        }


@dataclass
class Session:
    id: str
    turns: list[Turn] = field(default_factory=list)
    misses: int = 0
    ticket: str = ""          # set once handed off

    def add(self, role: str, text: str) -> None:
        self.turns.append(Turn(role, text))
