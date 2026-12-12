"""Run the assistant against eval/cases.jsonl and score it.

Three things are checked for every case:
  - did it do the right thing (answer / hand off / decline)?
  - for answers: did it cite the right section, and include the key fact?
  - for handoffs: was the reason right?
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .assistant import Assistant
from .config import Settings
from .handoff import HandoffQueue


@dataclass
class CaseResult:
    q: str
    expect: str
    got: str
    ok: bool
    notes: list[str] = field(default_factory=list)


def classify(reply) -> str:
    if reply.handoff:
        return "handoff"
    if reply.engine == "guard":
        return "decline"
    return "answer"


def run_eval(settings: Settings, cases_path: str | Path = "eval/cases.jsonl", llm=None) -> tuple[list[CaseResult], dict]:
    cases = [json.loads(line) for line in Path(cases_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    assistant = Assistant(settings, HandoffQueue(":memory:"), llm=llm)
    results = []

    for case in cases:
        assistant.sessions.clear()  # each case is its own conversation
        reply = assistant.ask(case["q"])
        got = classify(reply)
        notes = []
        ok = got == case["expect"]

        if ok and got == "answer":
            cited = [s.id for s in reply.sources]
            if case.get("source") and case["source"] not in cited:
                ok = False
                notes.append(f"cited {cited or 'nothing'}")
            for fact in case.get("must_include", []):
                if fact.lower() not in reply.text.lower():
                    ok = False
                    notes.append(f"missing '{fact}'")
        elif ok and got == "handoff" and case.get("reason") and reply.handoff.reason != case["reason"]:
            ok = False
            notes.append(f"reason {reply.handoff.reason}")
        elif not ok:
            notes.append(reply.text[:80])

        results.append(CaseResult(case["q"], case["expect"], got, ok, notes))

    def rate(kind):
        group = [r for r in results if r.expect == kind]
        return sum(r.ok for r in group), len(group)

    # the number that matters most: how often it answered something it shouldn't have
    should_not_answer = [r for r in results if r.expect != "answer"]
    false_answers = sum(r.got == "answer" for r in should_not_answer)

    metrics = {
        "answered_correctly": rate("answer"),
        "handed_off_correctly": rate("handoff"),
        "declined_correctly": rate("decline"),
        "answered_when_it_should_not": (false_answers, len(should_not_answer)),
        "overall": (sum(r.ok for r in results), len(results)),
    }
    return results, metrics


def format_report(results: list[CaseResult], metrics: dict) -> str:
    lines = ["| Check | Result |", "|---|---|"]
    for name, (hit, total) in metrics.items():
        lines.append(f"| {name.replace('_', ' ')} | {hit}/{total} |")
    failures = [r for r in results if not r.ok]
    if failures:
        lines += ["", "Failures:"]
        lines += [f"- [{r.expect} -> {r.got}] {r.q} ({'; '.join(r.notes)})" for r in failures]
    return "\n".join(lines)
