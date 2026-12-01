"""Text normalisation and rule-based priority detection."""
from __future__ import annotations

import re

_WS = re.compile(r"\s+")
_URL = re.compile(r"https?://\S+")
_EMAIL = re.compile(r"\S+@\S+\.\S+")
_NUM = re.compile(r"\b\d{6,}\b")  # long numbers: order ids, card numbers

URGENT_WORDS = {"urgent", "asap", "immediately", "emergency", "critical", "outage", "down"}


def clean_text(text: str) -> str:
    """Lowercase, strip URLs/emails/long numbers (PII-ish), collapse whitespace."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    t = _URL.sub(" ", text)
    t = _EMAIL.sub(" ", t)
    t = _NUM.sub(" ", t)
    return _WS.sub(" ", t).strip().lower()


def detect_priority(text: str) -> str:
    """'high' if urgency keywords appear, else 'normal'."""
    words = set(re.findall(r"[a-z]+", text.lower()))
    return "high" if words & URGENT_WORDS else "normal"
