"""Check requests before sending them to Pi or the voice AI."""

import re
from unicodedata import category

from src.config.config import Config

SIGNED_CDN = re.compile(
    r"(?i)(?:https?://)?(?:cdn\.discordapp\.com|media\.discordapp\.net)/[^\s?]+\?[^\s]+"
)
_KEY = re.compile(
    r"""(?ix)(?<![\w-])(?:
    (?:sk-|gh[pousr]_|github_pat_|AIza|xox[baprs]-|bearer\s+
    |[\w-]*(?:token|password|passwd|secret|passphrase|(?:api|secret|private)[_-]?key)["']?\s*[:=]\s*["']?)
    [a-z0-9_./+=-]{16,}
    |[\w-]{22,}\.[\w-]{6}\.[\w-]{25,}
    )"""
)


TOO_LONG = "Too long for the card. Shorten the text."
_EMPTY = "Enter some text."
_HIDDEN = "Remove hidden characters."


def normalize(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ")


def refusal(text: str, *, prompt: bool) -> tuple[str, str] | None:
    """A fixed code for the log, and what the model is told."""
    if not text.strip():
        return "empty", _EMPTY
    if len(text.encode("utf-16-le", errors="surrogatepass")) > 3800:
        return "too_long", "Use at most 1,900 characters; emoji may count twice."
    if "```" in text:
        return "code_fence", "Remove triple backticks."
    if any(c not in "\n\u200c\u200d" and category(c).startswith("C") for c in text):
        return "hidden_characters", _HIDDEN
    if prompt and re.match(r"\s*/[^/\s]+(?:\s|$)", text):
        return (
            "pi_command",
            "Pi may treat the first word as a slash command. Start with a description instead.",
        )
    return credentials(text)


def typed_refusal(text: str) -> str | None:
    if not text.strip():
        return _EMPTY
    if any(c not in "\n\u200c\u200d" and category(c).startswith("C") for c in text):
        return _HIDDEN
    if len(text.encode()) > 1000:
        return "Please split that message. The limit is 1,000 bytes (about 330 Chinese characters)."
    if reason := credentials(text):
        return reason[1]
    return None


def credentials(text: str) -> tuple[str, str] | None:
    if SIGNED_CDN.search(text):
        return (
            "private_url",
            "Remove private Discord download links. Use the message itself.",
        )
    if _KEY.search(text) or any(k in text for k in Config.credential_values()):
        return (
            "credentials",
            "This looks like it contains a password or key. Ask without it.",
        )
    return None
