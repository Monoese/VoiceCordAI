"""Checks before posting a local task."""

import re
from unicodedata import category

from src.config.config import Config

_KEY = re.compile(
    r"""(?ix)(?<![\w-])(?:
    (?:sk-|gh[pousr]_|github_pat_|AIza|xox[baprs]-|bearer\s+
    |[\w-]*(?:token|password|passwd|secret|passphrase|(?:api|secret|private)[_-]?key)["']?\s*[:=]\s*["']?)
    [a-z0-9_./+=-]{16,}
    |[\w-]{22,}\.[\w-]{6}\.[\w-]{25,}
    )"""
)


def refusal(text: str) -> tuple[str, str] | None:
    """A fixed code for the log, and what the model is told."""
    if not text.strip():
        return "empty", "Refused: empty task."
    if len(text.encode("utf-16-le", errors="surrogatepass")) > 3800:
        return "too_long", "Keep the task under 1,900 characters."
    if "```" in text:
        return "code_fence", "No code fences in tasks."
    if any(c not in "\n\u200c\u200d" and category(c).startswith("C") for c in text):
        return "hidden_characters", "Remove hidden characters from the task."
    if re.match(r"\s*/[^/\s]+(?:\s|$)", text):
        return "pi_command", "Describe the task without a Pi command."
    keys = (Config.DISCORD_TOKEN, Config.OPENAI_API_KEY, Config.GEMINI_API_KEY)
    if _KEY.search(text) or any(k and k in text for k in keys):
        return (
            "credentials",
            "This looks like it contains a password or key. Ask without it.",
        )
    return None
