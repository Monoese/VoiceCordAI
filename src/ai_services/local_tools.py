"""Tool declarations and argument checks, independent of transport."""

import json
import re
import unicodedata
from typing import TypedDict

LEAVE_CALL = {
    "type": "function",
    "name": "leave_call",
    "description": "Only when someone addresses the AI to dismiss it or stop listening to them. Never for friends talking to each other. Do not claim anyone left before confirmation.",
    "parameters": {
        "type": "object",
        "properties": {},
        "required": [],
        "additionalProperties": False,
    },
}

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
        "A new task can't see the files or memory of another one: use tell_task for those. "
        "Put the complete request in text, at most 1,900 characters. It will be public in Discord. "
        "Say in a few words what the tool reports. The result comes later. "
        "Never guess the result or repeat the request."
    ),
    "parameters": {
        "type": "object",
        "properties": {"text": {"type": "string", "minLength": 1, "maxLength": 1900}},
        "required": ["text"],
        "additionalProperties": False,
    },
}

_NUMBER = {"type": "integer", "minimum": 1}
READ_TASK = {
    "type": "function",
    "name": "read_task",
    "description": (
        "Use read_task before you answer about details of a task. "
        "Omit number to list tasks on this server and see which can continue."
    ),
    "parameters": {
        "type": "object",
        "properties": {"number": _NUMBER},
        "additionalProperties": False,
    },
}
TELL_TASK = {
    "type": "function",
    "name": "tell_task",
    "description": (
        "Change a running task or continue a finished one with its files and memory. "
        "If the task has an open question, this answers it instead. Use it only for "
        "a new request to the assistant or an answer to that question, even one word. "
        "Thanks or a comment is not a request. Never forward unrelated conversation. The text will be public in Discord. "
        "Queued does not mean the agent has read it."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "number": _NUMBER,
            "text": {"type": "string", "minLength": 1, "maxLength": 1900},
        },
        "required": ["number", "text"],
        "additionalProperties": False,
    },
}
CANCEL_TASK = {
    "type": "function",
    "name": "cancel_task",
    "description": "Stop one active Pi task, not the call. Ask which task if unclear. Never combine with another action.",
    "parameters": {
        "type": "object",
        "properties": {"number": _NUMBER},
        "required": ["number"],
        "additionalProperties": False,
    },
}
LOCAL_TOOLS = (RUN_LOCAL_TASK, READ_TASK, TELL_TASK, CANCEL_TASK)
OWNER_TASK_RULES = (
    "New tasks and continuations need the bot owner’s approval. Use tell_task only to continue a "
    "finished task, never to change running work or pass on an answer. Only the "
    "bot owner can change a running task or answer its questions in Discord. "
    "Do not collect spoken answers."
)
OWNER_TOOLS = (
    CANCEL_TASK,
    RUN_LOCAL_TASK,
    READ_TASK,
    {
        **TELL_TASK,
        "description": OWNER_TASK_RULES + " The request is public in Discord.",
    },
)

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


def _object(raw: str, max_size: int) -> dict:
    try:
        if len(raw) <= max_size:
            data = json.loads(raw, object_pairs_hook=_unique)
            if isinstance(data, dict):
                return data
    except (ValueError, RecursionError):
        pass
    raise ValueError("Invalid tool arguments")


def _arguments(data: dict, **limits: int) -> dict[str, str]:
    if data.keys() == limits.keys() and all(
        isinstance(value, str)
        and value.strip()
        and len(value) <= limits[key]
        and not re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff]", value)
        for key, value in data.items()
    ):
        return data
    raise ValueError("Invalid tool arguments")


def parse_display(raw: str) -> tuple[str, str]:
    data = _arguments(_object(raw, 32768), title=120, text=12000)
    return data["title"], data["text"]


class PiArgs(TypedDict, total=False):
    question: str
    options: list[str]
    name: str
    caption: str


class InvalidOptions(ValueError):
    pass


def _options(raw: object) -> list[str]:
    if not isinstance(raw, list) or not 2 <= len(raw) <= 4:
        raise InvalidOptions
    options = []
    seen = {"other", "other...", "skip"}
    for value in raw:
        if (
            not isinstance(value, str)
            or len(value.encode("utf-16-le", errors="surrogatepass")) > 160
            or any(
                unicodedata.category(c).startswith("C") or c in "\u2028\u2029"
                for c in value
            )
        ):
            raise InvalidOptions
        value = unicodedata.normalize("NFC", value.strip())
        key = unicodedata.normalize("NFKC", value).casefold()
        if not key or key in seen or len(value.encode("utf-16-le")) > 160:
            raise InvalidOptions
        seen.add(key)
        options.append(value)
    return options


def parse_pi_input(dialog: dict) -> tuple[str, PiArgs]:
    title = dialog.get("title")
    raw = dialog.get("placeholder")
    if not isinstance(raw, str):
        raise ValueError("Missing arguments")
    data = _object(raw, 16384)
    if title == "voicecordai:discord_ask":
        options = _options(data.pop("options")) if "options" in data else []
        question = _arguments(data, question=1500)["question"]
        args = PiArgs(question=question)
        if options:
            args["options"] = options
        return "discord_ask", args
    if title == "voicecordai:discord_send_file":
        if data.get("caption") == "":
            del data["caption"]
        limits = {"caption": 300} if "caption" in data else {}
        _arguments(data, name=255, **limits)
        return "discord_send_file", PiArgs(**data)
    raise ValueError("Unknown tool")


class UnknownProject(ValueError):
    pass


def parse_task(raw: str, projects: tuple[str, ...] = ()) -> tuple[str, str | None]:
    data = _object(raw, 24000)
    if projects and "project" in data:
        args = _arguments(data, text=1900, project=32)
        if args["project"] not in projects:
            raise UnknownProject
        return args["text"], args["project"]
    return _arguments(data, text=1900)["text"], None


def _number(data: dict) -> int:
    number = data.pop("number", None)
    if type(number) is not int or number < 1:
        raise ValueError("Invalid task number")
    return number


def parse_read(raw: str) -> int | None:
    data = _object(raw, 256)
    if not data:
        return None
    number = _number(data)
    if data:
        raise ValueError("Invalid lookup")
    return number


def parse_cancel(raw: str) -> int:
    number = parse_read(raw)
    if number is None:
        raise ValueError("Missing task number")
    return number


def parse_tell(raw: str) -> tuple[int, str]:
    data = _object(raw, 24000)
    return _number(data), _arguments(data, text=1900)["text"]
