"""Filter domain-bearing links and mask email and contiguous 10/16-digit numbers."""

import re
from dataclasses import dataclass
from urllib.parse import urlsplit


ALLOWED_HOSTS = frozenset({"support.example.com"})
EMAIL = re.compile(r"[\w.+%-]+@[\w-]+(?:\.[\w-]+)+")
CARD = re.compile(r"(?<!\d)[0-9]{16}(?!\d)")
PHONE = re.compile(r"(?<!\d)[0-9]{10}(?!\d)")

# Recognize authority-based schemes, including custom schemes such as git+ssh.
# A bare name needs a dotted DNS host with a non-numeric suffix, so quantities,
# version numbers and abbreviations such as "e.g." stay in the response.
SCHEME = r"[a-z][a-z0-9+.-]*://"
LABEL = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
DOMAIN = rf"(?:{LABEL}\.)+(?:[a-z]{{2,63}}|xn--[a-z0-9-]+)(?![\w-])"
LINK = re.compile(
    rf"(?P<email>(?<![\w.+%-]){EMAIL.pattern})"
    rf"|(?:\b(?:{SCHEME}|https?:)|(?<![\w:/])//(?=[^\s/])|(?<![\w@.])(?:www\.|{DOMAIN}))"
    r"""[^\s<>"`“”‘’\x00-\x20]*""",
    re.IGNORECASE,
)


def approved(url: str) -> bool:
    """Require an exact ASCII hostname with no userinfo, port or ambiguous authority."""
    try:
        # Supply a scheme only for parsing. Keep the original spelling in output.
        if url.startswith("//"):
            url = "https:" + url
        elif not re.match(SCHEME, url, re.IGNORECASE):
            url = "https://" + url
        parsed = urlsplit(url)
        return (parsed.scheme in {"http", "https"} and parsed.netloc.isascii()
                and parsed.hostname in ALLOWED_HOSTS and parsed.netloc.lower() == parsed.hostname
                and "\\" not in url)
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
        if match.group("email"):
            return token  # Leave the entire address for the email mask, including dotted local parts.
        url = token.rstrip(".,;!?:'")
        # Keep balanced delimiters in paths and restore unmatched prose punctuation.
        pairs = {")": "(", "]": "[", "}": "{"}
        while url and url[-1] in pairs and url.count(url[-1]) > url.count(pairs[url[-1]]):
            url = url[:-1].rstrip(".,;!?:'")
        if approved(url):
            return token
        removed += 1
        return "[LINK_REMOVED]" + token[len(url):]

    text = LINK.sub(filter_link, text)
    text, emails = EMAIL.subn("[EMAIL_REDACTED]", text)
    text, cards = CARD.subn("[CARD_REDACTED]", text)
    text, phones = PHONE.subn("[PHONE_REDACTED]", text)
    return Sanitized(text, emails, phones, cards, removed)
