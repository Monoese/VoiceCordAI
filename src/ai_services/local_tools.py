"""One-shot function declarations and validation independent of transport."""

import json
import re
from dataclasses import dataclass, field


def _schema(name: str, description: str, **limits: int) -> dict:
    return {
        "type": "function",
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": {
                key: {"type": "string", "minLength": 1, "maxLength": limit}
                for key, limit in limits.items()
            },
            "required": list(limits),
            "additionalProperties": False,
        },
    }


POST_CARD = _schema(
    "post_card",
    "Post a short reference card in Discord when requested.",
    title=80,
    body=1400,
) | {"strict": True}
# The voice APIs have no `strict` field, and some ignore the length limits.
RUN_LOCAL_TASK = _schema(
    "run_task",
    "Hand a task to an agent on the user's computer, or correct or extend the one "
    "that is running. Use it for anything that needs their files, programs or "
    "lengthy work. The agent cannot hear the conversation, so put everything it "
    "needs in `text`. Say in a few words that you are on it. The result comes "
    "later: never guess it.",
    text=4000,
)

# The output of a call that gets no result: stopped, or left to its card.
NO_RESULT = (
    "No result will be given in this call. If the task finishes, its card in the "
    "Discord channel shows the result. Tell the user that briefly if they wait for it."
)
# A call that everybody shares runs no tools of ours at all.
NOT_AVAILABLE = (
    "This tool is not available in this call. Nothing was done or posted. "
    "Tell the user that briefly."
)


@dataclass(frozen=True, slots=True)
class CardInput:
    title: str = field(repr=False)
    body: str = field(repr=False)


def _unique(items: list[tuple[str, object]]) -> dict:
    if len(dict(items)) != len(items):
        raise ValueError("Duplicate argument")
    return dict(items)


def _parse(raw: str, schema: dict, *, lines: bool = False) -> dict[str, str]:
    """`lines` allows line breaks and tabs in the values."""
    control = r"[\x00-\x08\x0b\x0c\x0e-\x1f" if lines else r"[\x00-\x1f"
    try:
        if len(raw.encode()) <= 8192:
            data = json.loads(raw, object_pairs_hook=_unique)
            fields = schema["parameters"]["properties"]
            if (
                isinstance(data, dict)
                and data.keys() == fields.keys()
                and all(
                    isinstance(v, str)
                    and v.strip()
                    and len(v) <= fields[k]["maxLength"]
                    and not re.search(control + r"\x7f-\x9f\ud800-\udfff]", v)
                    for k, v in data.items()
                )
            ):
                return data
    except (ValueError, RecursionError):
        pass
    raise ValueError("Invalid tool arguments")


def parse_card(raw: str) -> CardInput:
    return CardInput(**_parse(raw, POST_CARD))


def parse_task(raw: str) -> str:
    return _parse(raw, RUN_LOCAL_TASK, lines=True)["text"]
