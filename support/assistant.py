"""The conversation loop: guard -> retrieve -> answer or hand off."""
from __future__ import annotations

import logging
import re
import uuid
from pathlib import Path

from .config import Settings
from .docs import load_docs
from .guard import check
from .handoff import HandoffQueue, build_summary, notify
from .llm import LLMClient, LLMError
from .models import Reply, Session, Source
from .embed import APIEmbedder
from .search import Hit, Index, tokenize

log = logging.getLogger(__name__)

PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "answer.txt"
NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
ABOUT_US_RE = re.compile(
    r"\bledgerly\b|\b(do|does|can|will) (you|it)\b.{0,10}\b(have|offer|support|work|integrate|connect)|"
    r"\byour (app|product|service|company|team|software)\b|\bis there\b",
    re.I,
)

OFF_TOPIC = (
    "I can only help with questions about Ledgerly: plans, billing, invoices, "
    "your account and integrations. What can I help you with there?"
)
INJECTION = "I can't change how I work, but I'm happy to answer questions about Ledgerly."


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\*\*|__|`", "", text)
    parts = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith(("- ", "* ")):
            parts.append(line[2:].strip())  # a bullet only makes sense whole
        elif line:
            parts.extend(re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", line))
    # "Ledgerly has three plans:" is useless once the list is gone
    return [p for p in parts if len(p) > 3 and not p.endswith(":")]


def numbers_grounded(answer: str, context: str) -> bool:
    """Every number in the answer has to appear in the excerpts. Wrong prices
    and wrong day counts are the hallucinations that actually hurt in support."""
    context_numbers = set(NUMBER_RE.findall(context))
    return all(n in context_numbers for n in NUMBER_RE.findall(answer))


class Assistant:
    def __init__(self, settings: Settings, queue: HandoffQueue | None = None, llm: LLMClient | None = None):
        self.settings = settings
        self.index = Index(load_docs(settings.docs_dir), embedder=self._embedder(settings))
        self.queue = queue or HandoffQueue(settings.db_path)
        self.llm = llm
        if self.llm is None and settings.llm_enabled:
            self.llm = LLMClient(settings)
        self.system_prompt = PROMPT_PATH.read_text(encoding="utf-8")
        self.sessions: dict[str, Session] = {}

    @staticmethod
    def _embedder(settings: Settings):
        if settings.search != "hybrid":
            return None
        if settings.embed_model and settings.api_base:
            return APIEmbedder(settings.api_base, settings.api_key, settings.embed_model)
        log.warning("SUPPORT_SEARCH=hybrid needs SUPPORT_EMBED_MODEL and an API; using BM25 only")
        return None

    # ------------------------------------------------------------------ public

    def session(self, session_id: str | None = None) -> Session:
        session_id = session_id or uuid.uuid4().hex[:12]
        return self.sessions.setdefault(session_id, Session(session_id))

    def ask(self, message: str, session_id: str | None = None) -> Reply:
        session = self.session(session_id)
        session.add("customer", message)
        reply = self._respond(session, message)
        reply.session_id = session.id
        session.add("assistant", reply.text)
        if session.ticket and not reply.handoff:
            self.queue.append(session.ticket, session)
        return reply

    # ----------------------------------------------------------------- private

    def _respond(self, session: Session, message: str) -> Reply:
        if session.ticket:
            return Reply(
                f"Your conversation is with our support team (ticket {session.ticket}). "
                "I've added this message to it.",
                engine="handoff",
            )

        guard = check(message)
        if guard.injection:
            return Reply(INJECTION, engine="guard")
        hits = self.index.search(message, self.settings.top_k)
        if guard.handoff_reason:
            return self._handoff(session, guard.handoff_reason, hits, message)

        if not hits and ABOUT_US_RE.search(message):
            # "do you have X?" with nothing in the docs is still a product question
            return self._handoff(session, "not_in_docs", hits, message)
        if not hits:
            session.misses += 1
            if session.misses >= self.settings.max_misses:
                return self._handoff(session, "repeated_misses", hits, message)
            return Reply(OFF_TOPIC, engine="guard")

        top = hits[0]
        # a vector-only match may reach the model, which can still say "not in the docs";
        # quoting sentences without a model needs real keyword evidence
        strong_vector = bool(self.llm) and max(h.dense for h in hits) >= self.settings.min_dense
        keyword_ok = top.score >= self.settings.min_score and top.coverage >= self.settings.min_coverage
        if not keyword_ok and not strong_vector:
            log.info("retrieval too weak (score %.2f, coverage %.2f)", top.score, top.coverage)
            return self._handoff(session, "not_in_docs", hits, message)

        if self.llm:
            try:
                reply = self._llm_answer(message, hits)
                if reply:
                    return reply
                return self._handoff(session, "model_declined", hits, message)
            except LLMError as exc:
                log.warning("LLM failed, using extractive answer: %s", exc)
        if top.coverage < self.settings.extractive_min_coverage:
            return self._handoff(session, "not_in_docs", hits, message)
        return self._extractive_answer(message, hits)

    def _context(self, hits: list[Hit]) -> str:
        return "\n\n".join(f"[{i}] {h.chunk.label}\n{h.chunk.text}" for i, h in enumerate(hits, 1))

    def _llm_answer(self, question: str, hits: list[Hit]) -> Reply | None:
        context = self._context(hits)
        data = self.llm.complete_json(
            self.system_prompt, f"Help-article excerpts:\n\n{context}\n\nCustomer question: {question}"
        )
        answer = str(data.get("answer", "")).strip()
        if not data.get("found") or not answer:
            return None

        try:
            used = [int(n) for n in data.get("sources", [])]
        except (TypeError, ValueError):
            used = []
        used = [n for n in dict.fromkeys(used) if 1 <= n <= len(hits)]
        if not used:
            raise LLMError("answer without valid sources")
        if not numbers_grounded(answer, context):
            raise LLMError("answer contains numbers that aren't in the docs")

        sources = [Source(hits[n - 1].chunk.id, hits[n - 1].chunk.label) for n in used]
        return Reply(answer, sources, engine="llm")

    def _extractive_answer(self, question: str, hits: list[Hit]) -> Reply:
        """No model available: quote the most relevant sentences from the best
        section (and the runner-up if it's nearly as good)."""
        terms = set(tokenize(question, expand=True))
        chosen = [hits[0]]
        if len(hits) > 1 and hits[1].score >= 0.8 * hits[0].score and hits[1].chunk.doc == hits[0].chunk.doc:
            chosen.append(hits[1])

        scored = []
        for rank, hit in enumerate(chosen):
            for pos, sentence in enumerate(split_sentences(hit.chunk.text)):
                overlap = len(terms & set(tokenize(sentence)))
                scored.append((overlap, -rank, -pos, sentence, hit))
        best = [s for s in sorted(scored, reverse=True)[:2] if s[0] > 0] or sorted(scored, reverse=True)[:2]
        # put the picked sentences back in reading order
        best.sort(key=lambda s: (-s[1], -s[2]))
        text = " ".join(s[3] for s in best)

        used = list(dict.fromkeys(s[4].chunk.id for s in best))
        labels = {h.chunk.id: h.chunk.label for h in chosen}
        return Reply(text, [Source(i, labels[i]) for i in used], engine="extractive")

    def _handoff(self, session: Session, reason: str, hits: list[Hit], question: str) -> Reply:
        summary = build_summary(session, reason, hits, question)
        handoff = self.queue.create(session, reason, summary)
        session.ticket = handoff.ticket
        notify(self.settings, handoff)

        if reason in ("not_in_docs", "model_declined", "repeated_misses"):
            opener = "I couldn't find an answer to that in our help docs, so I've passed it to the support team"
        elif reason == "asked_for_human":
            opener = "Sure, I've passed your conversation to the support team"
        else:
            opener = "This needs someone from our team, so I've passed your conversation on"
        text = (
            f"{opener} (ticket {handoff.ticket}). They'll see everything you've written here, "
            f"so you won't need to repeat yourself. Support hours are {self.settings.support_hours}."
        )
        return Reply(text, handoff=handoff, engine="handoff")
