"""Filter domain-bearing links and mask email and grouped or contiguous 10/16-digit numbers."""

import re
from dataclasses import dataclass
from urllib.parse import urlsplit


ALLOWED_HOSTS = frozenset({"support.example.com"})
EMAIL = re.compile(r"[\w.+%-]+@[\w-]+(?:\.[\w-]+)+")
# Consume a whole run before deciding its type. Never redact just the first ten digits of a card.
SPACE = r"[^\S\r\n]"
SEPARATOR = rf"(?:{SPACE}*[-\u2010\u2011]{SPACE}*|{SPACE}+)"
# Keep the hour of a timestamp separate from the preceding date.
NUMBER = re.compile(rf"(?<!\d)[0-9]+(?:{SEPARATOR}(?![0-9]{{1,2}}:[0-9]{{2}}\b)[0-9]+)*(?!\d)")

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
    removed = phones = cards = 0

    def mask_number(match):
        nonlocal phones, cards
        value = match.group()
        # Only whitespace can separate values. Keep contiguous and hyphenated digits together.
        groups = re.split(rf"(?<=\d)({SPACE}+)(?=\d)", value)
        # At each boundary, keep the choice that masks the most digits so far.
        # This retains complete groupings and lets unrelated groups pass through.
        masked_digits = {0: 0}
        choices = {}
        digits = 0
        for index in range(0, len(groups), 2):
            group = groups[index]
            separator = groups[index + 1] if index + 1 < len(groups) else ""
            previous = digits
            digits += sum(char.isdigit() for char in group)
            masked_digits[digits] = masked_digits[previous]
            choices[digits] = (previous, 0, group, separator)
            # If both masks improve the score equally, prefer the 16-digit one.
            for width in (16, 10):
                start = digits - width
                if start in masked_digits and masked_digits[start] + width > masked_digits[digits]:
                    masked_digits[digits] = masked_digits[start] + width
                    choices[digits] = (start, width, "", separator)

        parts = []
        while digits:
            digits, width, group, separator = choices[digits]
            if width == 16:
                cards += 1
                group = "[CARD_REDACTED]"
            elif width == 10:
                phones += 1
                group = "[PHONE_REDACTED]"
            parts.append(group + separator)
        return "".join(reversed(parts))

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
    text = NUMBER.sub(mask_number, text)
    return Sanitized(text, emails, phones, cards, removed)
