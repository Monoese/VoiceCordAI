"""One-shot function declarations and validation independent of transport."""

import json
import re
from dataclasses import dataclass, field


def _schema(name: str, description: str, **limits: int) -> dict:
    return {
        "type": "function",
        "name": name,
        "description": description,
        "strict": True,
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
)
RUN_LOCAL_TASK = _schema(
    "run_task", "Delegate a task or amend the current task.", text=4000
)


@dataclass(frozen=True, slots=True)
class CardInput:
    title: str = field(repr=False)
    body: str = field(repr=False)


def _unique(items: list[tuple[str, object]]) -> dict:
    if len(dict(items)) != len(items):
        raise ValueError("Duplicate argument")
    return dict(items)


def _parse(raw: str, schema: dict) -> dict[str, str]:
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
                    and not re.search(r"[\x00-\x1f\x7f-\x9f\ud800-\udfff]", v)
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
    return _parse(raw, RUN_LOCAL_TASK)["text"]
