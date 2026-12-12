"""Turning a conversation into something a support agent can pick up cold."""
from __future__ import annotations

import json
import logging
import sqlite3
import urllib.request

from .config import Settings
from .models import Handoff, Session
from .search import Hit

log = logging.getLogger(__name__)

REASONS = {
    "not_in_docs": "The answer isn't in the help docs.",
    "repeated_misses": "Several questions in a row couldn't be answered from the docs.",
    "asked_for_human": "Customer asked to talk to a person.",
    "refund_request": "Refund or billing correction requested (needs billing team).",
    "account_recovery": "Account access / 2FA recovery (needs identity check).",
    "security_incident": "Possible unauthorised access to the account.",
    "legal": "Legal or data-protection request.",
    "frustrated_customer": "Customer sounds frustrated.",
    "model_declined": "The model judged the docs insufficient to answer.",
}

NEXT_STEP = {
    "refund_request": "Check the payment history and apply the refund policy in billing-and-refunds.md.",
    "account_recovery": "Run the identity check before removing 2FA (up to 2 business days).",
    "security_incident": "Lock the account sessions and contact the owner by email.",
    "legal": "Forward to the DPO / legal mailbox.",
}


def build_summary(session: Session, reason: str, hits: list[Hit], question: str) -> str:
    """Plain-text handoff note. Deterministic on purpose: the agent should be
    able to trust that nothing in it was made up."""
    lines = [
        f"Reason: {REASONS.get(reason, reason)}",
        f"Latest question: {question.strip()}",
    ]
    earlier = [t.text for t in session.turns if t.role == "customer" and t.text.strip() != question.strip()]
    if earlier:
        lines.append("Earlier in the conversation:")
        lines += [f"  - {text[:200]}" for text in earlier[-4:]]
    if hits:
        lines.append("Closest help articles checked:")
        lines += [f"  - {h.chunk.label} ({h.chunk.id}, score {h.score:.1f})" for h in hits[:3]]
    else:
        lines.append("No related help articles found.")
    if reason in NEXT_STEP:
        lines.append(f"Suggested next step: {NEXT_STEP[reason]}")
    return "\n".join(lines)


class HandoffQueue:
    def __init__(self, path: str = "handoffs.db"):
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.execute(
            """CREATE TABLE IF NOT EXISTS handoffs (
                ticket TEXT PRIMARY KEY, session_id TEXT, reason TEXT,
                summary TEXT, transcript TEXT, status TEXT DEFAULT 'open', created_at TEXT)"""
        )

    def _next_ticket(self) -> str:
        (count,) = self.conn.execute("SELECT COUNT(*) FROM handoffs").fetchone()
        return f"H-{count + 1:04d}"

    def create(self, session: Session, reason: str, summary: str) -> Handoff:
        handoff = Handoff(self._next_ticket(), reason, summary, session.id)
        transcript = json.dumps([t.__dict__ for t in session.turns], ensure_ascii=False)
        with self.conn:
            self.conn.execute(
                "INSERT INTO handoffs (ticket, session_id, reason, summary, transcript, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (handoff.ticket, session.id, reason, summary, transcript, handoff.created_at),
            )
        return handoff

    def append(self, ticket: str, session: Session) -> None:
        """Customer kept writing after the handoff: keep the transcript current."""
        transcript = json.dumps([t.__dict__ for t in session.turns], ensure_ascii=False)
        with self.conn:
            self.conn.execute("UPDATE handoffs SET transcript = ? WHERE ticket = ?", (transcript, ticket))

    def open_tickets(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT ticket, reason, summary, created_at FROM handoffs WHERE status = 'open' ORDER BY created_at"
        ).fetchall()
        return [dict(zip(("ticket", "reason", "summary", "created_at"), r)) for r in rows]

    def close(self) -> None:
        self.conn.close()


def _post(url: str, payload: dict) -> None:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        resp.read()


def notify(settings: Settings, handoff: Handoff) -> None:
    """Ping the team. A failed notification is logged, never shown to the customer:
    the ticket is already saved either way."""
    text = f"New handoff {handoff.ticket}\n{handoff.summary}"
    try:
        if settings.webhook_url:
            _post(settings.webhook_url, {"text": text})  # Slack-style incoming webhook
        if settings.telegram_token and settings.telegram_chat_id:
            _post(
                f"https://api.telegram.org/bot{settings.telegram_token}/sendMessage",
                {"chat_id": settings.telegram_chat_id, "text": text[:4000]},
            )
    except Exception as exc:  # noqa: BLE001 - notification is best effort
        log.warning("could not notify team about %s: %s", handoff.ticket, exc)
