from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .assistant import Assistant
from .config import Settings
from .evaluate import format_report, run_eval
from .handoff import HandoffQueue


def print_reply(reply) -> None:
    print(f"\nassistant> {reply.text}")
    if reply.sources:
        print("  sources: " + "; ".join(f"{s.label} ({s.id})" for s in reply.sources))
    if reply.handoff:
        print(f"  [handoff {reply.handoff.ticket}]\n" + "\n".join("    " + l for l in reply.handoff.summary.splitlines()))


def chat(assistant: Assistant) -> None:
    print(f"Loaded {len(assistant.index.chunks)} help sections. Ctrl+D to quit.")
    session = assistant.session()
    while True:
        try:
            message = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if message:
            print_reply(assistant.ask(message, session.id))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="support", description="Docs-only support assistant with human handoff")
    parser.add_argument("--docs", help="folder of Markdown help articles (default: sample-docs)")
    parser.add_argument("--offline", action="store_true", help="don't call an LLM even if one is configured")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("chat", help="interactive chat in the terminal")
    ask = sub.add_parser("ask", help="answer one question")
    ask.add_argument("question")
    ask.add_argument("--json", action="store_true")
    srv = sub.add_parser("serve", help="run the HTTP API")
    srv.add_argument("--host", default="127.0.0.1")
    srv.add_argument("--port", type=int, default=8000)
    ev = sub.add_parser("eval", help="run the evaluation set")
    ev.add_argument("--cases", default="eval/cases.jsonl")
    ev.add_argument("--write", help="also save the report to this file")
    sub.add_parser("handoffs", help="list open handoff tickets")

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)-7s %(message)s")

    settings = Settings.from_env()
    if args.docs:
        settings.docs_dir = args.docs
    if args.offline:
        settings.api_base = ""

    if args.command == "eval":
        results, metrics = run_eval(settings, args.cases)
        report = format_report(results, metrics)
        print(f"engine: {'llm:' + settings.model if settings.llm_enabled else 'offline (extractive)'}\n")
        print(report)
        if args.write:
            Path(args.write).write_text(report + "\n", encoding="utf-8")
        wrong_answers, _ = metrics["answered_when_it_should_not"]
        ok, total = metrics["overall"]
        # answering something it shouldn't is the failure we never accept
        return 1 if wrong_answers or ok / total < 0.85 else 0

    if args.command == "handoffs":
        queue = HandoffQueue(settings.db_path)
        tickets = queue.open_tickets()
        for t in tickets:
            print(f"{t['ticket']}  {t['created_at']}  {t['reason']}\n" + "\n".join("    " + l for l in t["summary"].splitlines()))
        if not tickets:
            print("No open handoffs.")
        return 0

    try:
        assistant = Assistant(settings)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.command == "ask":
        reply = assistant.ask(args.question)
        if args.json:
            print(json.dumps(reply.to_dict(), ensure_ascii=False, indent=2))
        else:
            print_reply(reply)
    elif args.command == "chat":
        chat(assistant)
    elif args.command == "serve":
        from .server import serve

        serve(assistant, args.host, args.port)
    return 0
