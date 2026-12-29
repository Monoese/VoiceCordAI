"""Discord inline sources. Never guess a destination from a clipped address."""

import re
from collections.abc import Callable

from src.bot.session.notices import clip

# A flat label and a URL (including e.g. Wikipedia's parenthesized titles).
# Possessive runs keep a malformed long destination cheap to reject.
_LINK = re.compile(
    r"\[((?:\\[^\r\n]|[^\\\[\]\r\n]++)*+)\]\(((?:[^()\r\n]++|\([^()\r\n]*+\))*+)\)"
)
# Unsupported masking (nested labels, multiline destinations, etc.) must not
# bypass validation when Discord interprets more Markdown than we do.
_MASK = re.compile(_LINK.pattern + r"|\]\([^\r\n)]*+\)?")
_WEB = re.compile(
    r"https?://([a-z0-9][a-z0-9.-]*(?::[0-9]{1,5})?)(?:[/?#][^\s\\<>\[\]\x60]*)?",
    re.ASCII | re.IGNORECASE,
)


def without_citations(text: str) -> str:
    """Internal citation IDs are not Discord links, even when grouped."""
    return re.sub(r"\ue200cite\ue202[^\ue200\ue201]*\ue201", "", text)


def display_links(text: str, scrub: Callable[[str], str]) -> str:
    # A token=... match can swallow the closing parenthesis and part of the
    # next link. Retire the whole sensitive span before scrubbing the prose.
    def redact(match: re.Match[str]) -> str:
        link = match[0]
        return link if scrub(link) == link else "[redacted]"

    def source(match: re.Match[str]) -> str:
        label, target = match.groups()
        if label is None:
            return "] [link removed]"
        if target.startswith("<") and target.endswith(">"):
            target = target[1:-1]
        web = _WEB.fullmatch(target)
        if not web or not target.isprintable():
            return "[link removed]"
        # Keep ordinary titles, but never display a model-supplied address,
        # formatting or invisible characters in place of the actual authority.
        if not re.fullmatch(r"[\w '’\-]+", label) or not label.strip():
            label = web[1]
        target = target.replace("(", "%28").replace(")", "%29")
        return f"[{label}]({target})"

    return _MASK.sub(source, scrub(_LINK.sub(redact, without_citations(text))))


def clip_links(text: str, limit: int) -> str:
    preview = clip(text, limit)
    if len(preview) < len(text):
        for match in _LINK.finditer(text):
            if match.start() < len(preview) < match.end():
                return text[: match.start()].rstrip()
    return preview
