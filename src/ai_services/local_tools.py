"""Tool declarations and argument checks, independent of transport."""

import json
import re

SHOW_TEXT = {
    "type": "function",
    "name": "show_text",
    "description": (
        "Show details publicly in the Discord text channel. Use a short title "
        "and Discord formatting in text. Do not include secrets."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "title": {"type": "string", "minLength": 1, "maxLength": 120},
            "text": {"type": "string", "minLength": 1, "maxLength": 12000},
        },
        "required": ["title", "text"],
        "additionalProperties": False,
    },
}

RUN_LOCAL_TASK = {
    "type": "function",
    "name": "run_task",
    "description": (
        "Ask a local agent to use files or programs or do lengthy work. "
        "Each task must stand on its own: the agent hasn't heard this conversation. "
        "Put the complete request in text, at most 1,900 characters. It will be public in Discord. "
        "Say in a few words what the tool reports. The result comes later on the card. "
        "Never guess the result or repeat the request."
    ),
    "parameters": {
        "type": "object",
        "properties": {"text": {"type": "string", "minLength": 1, "maxLength": 1900}},
        "required": ["text"],
        "additionalProperties": False,
    },
}

NO_RESULT = (
    "No result will be given in this call. If the task finishes, its card in the "
    "Discord channel shows the result. Tell the user that briefly if they wait for it."
)
NOT_AVAILABLE = (
    "This tool is not available in this call. Nothing was done or posted. "
    "Tell the user that briefly."
)


def _unique(items: list[tuple[str, object]]) -> dict:
    if len(dict(items)) != len(items):
        raise ValueError("Duplicate argument")
    return dict(items)


def _arguments(raw: str, max_size: int, **limits: int) -> dict[str, str]:
    try:
        if len(raw) <= max_size:
            data = json.loads(raw, object_pairs_hook=_unique)
            if (
                isinstance(data, dict)
                and data.keys() == limits.keys()
                and all(
                    isinstance(value, str)
                    and value.strip()
                    and len(value) <= limits[key]
                    and not re.search(
                        r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff]", value
                    )
                    for key, value in data.items()
                )
            ):
                return data
    except (ValueError, RecursionError):
        pass
    raise ValueError("Invalid tool arguments")


def parse_display(raw: str) -> tuple[str, str]:
    data = _arguments(raw, 32768, title=120, text=12000)
    return data["title"], data["text"]


def parse_task(raw: str) -> str:
    return _arguments(raw, 24000, text=1900)["text"]
