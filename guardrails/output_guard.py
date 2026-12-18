"""Output guardrail: mask personal data and strip links to non-allowed domains.

Masking order matters: 16-digit card-like numbers are masked BEFORE 10-digit
mobile numbers, otherwise the phone pattern would consume part of a card number.
Links are filtered by their parsed domain against an allow-list.
"""
from __future__ import annotations

import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = {"zomato.com", "help.zomato.com", "support.zomato.com"}

_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_CARD = re.compile(r"\b(?:\d[ -]?){16}\b")
_PHONE = re.compile(r"\b\d{10}\b")
_URL = re.compile(r"https?://[^\s]+")


def _filter_link(match: re.Match) -> str:
    url = match.group(0)
    host = (urlparse(url).hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    if host in ALLOWED_DOMAINS:
        return url
    return "[link removed]"


def sanitize_output(text: str) -> dict:
    """Return {'clean', 'masked_email', 'masked_card', 'masked_phone', 'removed_link'}."""
    out = text
    n_email = len(_EMAIL.findall(out)); out = _EMAIL.sub("[email masked]", out)
    n_card = len(_CARD.findall(out)); out = _CARD.sub("[card masked]", out)   # before phones
    n_phone = len(_PHONE.findall(out)); out = _PHONE.sub("[phone masked]", out)
    removed = 0

    def _count_and_filter(m):
        nonlocal removed
        res = _filter_link(m)
        if res == "[link removed]":
            removed += 1
        return res

    out = _URL.sub(_count_and_filter, out)
    return {"clean": out, "masked_email": n_email, "masked_card": n_card,
            "masked_phone": n_phone, "removed_link": removed}
