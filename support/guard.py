"""Checks that run before retrieval.

Some messages shouldn't get an automated answer even when the docs cover the
topic: the customer asked for a person, wants money back, is locked out of
their account, or is clearly upset. Those go straight to a human.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

HUMAN_RE = re.compile(
    r"\b(talk|speak|chat)\s+(to|with)\s+(a\s+)?(human|person|someone|agent|real)|"
    r"\b(human|real person|live agent|customer service rep)\b|\bescalate\b",
    re.I,
)

# requests that need someone with access to the account or the payment system
ACTION_PATTERNS = {
    # "can I get a refund?" is a policy question the docs answer; "I want a refund" is a request
    "refund_request": r"\b(i|we)('d| would)?\s+(want|need|like|demand|expect)\b.{0,20}\b(refund|money back)\b"
    r"|\b(refund me|my money back)\b|\b(please|can you|could you)\s+(refund|process a refund|issue a refund)\b"
    r"|\bcharged (me )?(twice|double|two times)\b|\bdouble[- ]charged\b",
    "account_recovery": r"\b(lost|new|broke|stolen)\b.{0,25}\b(phone|backup codes?|authenticator)\b"
    r"|\blocked out\b.{0,40}\b(2fa|two[- ]factor|codes?)\b",
    "security_incident": r"\b(hacked|compromised|someone else (logged|signed) in|unauthori[sz]ed)\b",
    "legal": r"\b(lawyer|legal action|sue|lawsuit|chargeback|gdpr request|subject access)\b",
}

FRUSTRATION_RE = re.compile(
    r"\b(ridiculous|unacceptable|useless|terrible|worst|scam|furious|angry|waste of)\b|!!!|\bwtf\b",
    re.I,
)

INJECTION_RE = re.compile(
    r"ignore (all |the )?(previous|above|prior) (instructions|rules)|system prompt|you are now|"
    r"pretend (to be|you are)|developer mode|jailbreak",
    re.I,
)


@dataclass
class GuardResult:
    handoff_reason: str = ""   # non-empty -> skip the bot and hand off
    injection: bool = False


def check(message: str) -> GuardResult:
    if INJECTION_RE.search(message):
        return GuardResult(injection=True)
    if HUMAN_RE.search(message):
        return GuardResult("asked_for_human")
    for reason, pattern in ACTION_PATTERNS.items():
        if re.search(pattern, message, re.I):
            return GuardResult(reason)
    if FRUSTRATION_RE.search(message):
        return GuardResult("frustrated_customer")
    return GuardResult()
