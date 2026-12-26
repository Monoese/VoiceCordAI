"""One tool declaration and its argument check, independent of transport."""

import json
import re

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


def parse_task(raw: str) -> str:
    try:
        if len(raw) <= 24000:
            data = json.loads(raw, object_pairs_hook=_unique)
            if isinstance(data, dict) and data.keys() == {"text"}:
                text = data["text"]
                if (
                    isinstance(text, str)
                    and text.strip()
                    and len(text) <= 1900
                    and not re.search(
                        r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff]", text
                    )
                ):
                    return text
    except (ValueError, RecursionError):
        pass
    raise ValueError("Invalid tool arguments")
