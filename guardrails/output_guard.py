"""Sanitize explicit HTTP(S) and www links, email and contiguous 10/16-digit numbers."""

import re
from dataclasses import dataclass
from urllib.parse import urlsplit


ALLOWED_HOSTS = frozenset({"support.example.com"})
LINK = re.compile(r"""(?:https?:/{0,2}|(?<![\w@.])www\.)[^\s<>"\x00-\x20]*""", re.I)
EMAIL = re.compile(r"[\w.+%-]+@[\w-]+(?:\.[\w-]+)+")
CARD = re.compile(r"(?<!\d)[0-9]{16}(?!\d)")
PHONE = re.compile(r"(?<!\d)[0-9]{10}(?!\d)")


def approved(url: str) -> bool:
    """Require an exact ASCII hostname with no userinfo, port or ambiguous authority."""
    try:
        parsed = urlsplit("https://" + url if url.lower().startswith("www.") else url)
        return (parsed.scheme.lower() in {"http", "https"} and parsed.netloc.isascii()
                and parsed.netloc.lower() in ALLOWED_HOSTS and "\\" not in url)
    except ValueError:
        return False


@dataclass(frozen=True)
class Sanitized:
    text: str
    emails: int
    phones: int
    cards: int
    links_removed: int


def sanitize(text: str) -> Sanitized:
    """Remove unsafe links first, then mask personal data in surviving text."""
    removed = 0

    def filter_link(match):
        nonlocal removed
        token = match.group()
        url = token.rstrip(".,;!?")
        # Preserve a closing prose parenthesis, but keep balanced parentheses in URL paths.
        while url.endswith(")") and url.count(")") > url.count("("):
            url = url[:-1]
        if approved(url):
            return token
        removed += 1
        return "[LINK_REMOVED]" + token[len(url):]

    text = LINK.sub(filter_link, text)
    text, emails = EMAIL.subn("[EMAIL_REDACTED]", text)
    text, cards = CARD.subn("[CARD_REDACTED]", text)
    text, phones = PHONE.subn("[PHONE_REDACTED]", text)
    return Sanitized(text, emails, phones, cards, removed)
