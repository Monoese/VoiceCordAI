"""One socket's Responses steps. Only the reader and serialized submitter mutate this."""

import secrets
import time
from dataclasses import dataclass, field
from typing import Any

from src.ai_services.events import (
    ControlEventSink,
    DelegationFinishedEvent,
    DelegationSearchEvent,
    ToolBatchRequestedEvent,
    ToolCall,
    ToolOutput,
)
from src.utils.logger import get_logger
from src.utils.safe_log import safe_code

logger = get_logger(__name__)


def _failure_code(response: dict[str, Any]) -> str:
    error = response.get("error")
    return safe_code(
        error.get("code") if isinstance(error, dict) else None, "response_failed"
    )


@dataclass(slots=True)
class _Step:
    response_id: str | None
    calls: dict[str, tuple[int, ToolCall]] = field(default_factory=dict)
    positions: dict[int, str] = field(default_factory=dict)
    batch_id: str | None = None
    searches: set[str | int] = field(default_factory=set)
    claimed: bool = False
    awaiting_continuation: bool = False
    started_at: float = field(default_factory=time.monotonic)


class ResponseSteps:
    def __init__(self, epochs: tuple[int, int], emit: ControlEventSink):
        self.epochs = epochs
        self.emit = emit
        self.active: dict[str, _Step] = {}
        self.seen: set[str] = set()
        self.responses: set[str] = set()
        self.calls: set[str] = set()
        # ID-less items carry no authority. Remember only their call IDs and
        # which delegations were still open, never the names or arguments.
        self.pending: dict[str, frozenset[str]] = {}
        self.lost: set[str] = set()
        self.steps = 0

    def start(self, key: str, response: str | None) -> bool:
        if (
            key in self.seen
            or len(self.active) >= 16
            or self.steps >= 512
            or (response is not None and self._bound(response))
        ):
            return False
        if any(step.awaiting_continuation for step in self.active.values()):
            logger.info(
                "OpenAI Live window=%s.%s new delegation while waiting for a continuation.",
                *self.epochs,
            )
        self.seen.add(key)
        self.active[key] = _Step(response)
        self.steps += 1
        return True

    def _bound(self, response: str) -> bool:
        return response in self.responses or any(
            s.response_id == response for s in self.active.values()
        )

    def _retire(self, key: str) -> _Step:
        step = self.active.pop(key)
        self.calls.update(step.calls)
        if step.response_id:
            self.responses.add(step.response_id)
        return step

    def _finish(self, key: str | None, status: str, *, code: str | None = None) -> None:
        step = self._retire(key) if key else None
        if step:
            for call_id, candidates in tuple(self.pending.items()):
                if candidates.isdisjoint(self.active):
                    del self.pending[call_id]
                    self.lost.add(call_id)
                    status, code = "failed", code or "unmatched_tool"
        if code:
            logger.warning(
                "OpenAI Live window=%s.%s delegation failed code=%s.",
                *self.epochs,
                code,
            )
        elif step:
            logger.info(
                "OpenAI Live window=%s.%s delegation finished status=%s after_ms=%d.",
                *self.epochs,
                status,
                (time.monotonic() - step.started_at) * 1000,
            )
        self.emit(
            DelegationFinishedEvent(
                *self.epochs, key, step.response_id if step else None, status
            )
        )

    def expire(self, key: str) -> None:
        if key in self.active:
            self._finish(key, "expired")

    def _add(self, step: _Step, item: Any, index: Any) -> bool:
        if not isinstance(item, dict) or not isinstance(item.get("type"), str):
            return False
        if item["type"] != "function_call":
            return True
        if not all(
            isinstance(item.get(k), str) and item[k].strip()
            for k in ("call_id", "name", "arguments")
        ):
            return False
        if item["call_id"] in self.lost:
            return True  # Never run an orphan if it reappears in a snapshot.
        call = ToolCall(item["call_id"], item["name"], item["arguments"])
        # Receipt order is only a fallback; explicit positions (including
        # completed snapshots) must be one-to-one and stable across replays.
        if index is not None:
            if type(index) is not int or index < 0:
                return False
            if step.positions.setdefault(index, call.call_id) != call.call_id:
                return False
        if call.call_id in step.calls:
            previous, known = step.calls[call.call_id]
            if index is not None:
                if previous != index and step.positions.get(previous) == call.call_id:
                    return False
                step.calls[call.call_id] = index, call
            return known == call
        if (
            call.call_id in self.calls
            or any(call.call_id in other.calls for other in self.active.values())
            or len(step.calls) >= 32
            or len(call.arguments_json) > 32768
        ):
            return False
        if index is None:
            index = len(step.calls)
        self.pending.pop(call.call_id, None)
        step.calls[call.call_id] = (index, call)
        return True

    def _unmatched_tools(self, payload: dict[str, Any], *, idless: bool) -> bool:
        """Only a bound response can confirm an item that arrived without IDs."""
        match payload:
            case {"type": "response.output_item.done", "item": item}:
                items = [item]
            case {"type": "response.completed", "response": {"output": list(items)}}:
                pass
            case _:
                return False
        ids = {
            call_id
            for item in items
            if isinstance(item, dict)
            and item.get("type") == "function_call"
            and isinstance(call_id := item.get("call_id"), str)
        }
        new = ids - self.lost - self.calls
        for step in self.active.values():
            new.difference_update(step.calls)
        if (
            new
            and idless
            and self.active
            and payload["type"] == "response.output_item.done"
        ):
            for call_id in new:
                self.pending.setdefault(call_id, frozenset(self.active))
        elif new:
            for call_id in new:
                self.pending.pop(call_id, None)
            self.lost.update(new)
            self._finish(None, "failed", code="unmatched_tool")
        return bool(ids)

    def _search(self, key: str, step: _Step, payload: dict[str, Any]) -> None:
        """One response may search in parallel, then continue with another tool."""
        was_searching = bool(step.searches)
        kind = payload["type"]
        if kind == "response.completed":
            step.searches.clear()
        else:
            item = payload.get("item")
            if kind == "response.output_item.done":
                if not isinstance(item, dict) or item.get("type") != "web_search_call":
                    return
                identifier = item.get("id")
            else:
                identifier = payload.get("item_id")
            if not isinstance(identifier, str):
                index = payload.get("output_index")
                identifier = index if type(index) is int else -1
            if kind == "response.web_search_call.searching":
                if len(step.searches) < 32:
                    step.searches.add(identifier)
            else:
                step.searches.discard(identifier)
                step.searches.discard(-1)
        if was_searching != bool(step.searches):
            self.emit(DelegationSearchEvent(*self.epochs, key, bool(step.searches)))

    def receive(self, key: str | None, payload: dict[str, Any]) -> bool:
        kind = payload.get("type")
        response = payload.get("response", {})
        if not isinstance(kind, str) or not isinstance(response, dict):
            return False
        rid = response.get("id") or payload.get("response_id")
        if rid is not None and (not isinstance(rid, str) or not rid.strip()):
            return False
        if rid in self.responses:
            return True
        if key is None and rid:
            key = next(
                (k for k, s in self.active.items() if s.response_id == rid), None
            )
        if key not in self.active:
            if key in self.seen or self._unmatched_tools(
                payload, idless=key is None and rid is None
            ):
                return True
            # A continuation may omit delegation_id. Never infer speech
            # authority for an unmatched tool, even with only one waiter.
            if key is None and rid:
                waiting = [k for k, s in self.active.items() if s.awaiting_continuation]
                if len(waiting) == 1:
                    key = waiting[0]
        if not key or key not in self.active:
            if kind != "response.failed":
                return False
            self._finish(None, "failed", code=_failure_code(response))
            return True
        step = self.active[key]
        if rid and step.response_id != rid:
            if self._bound(rid) or (
                step.response_id is not None
                and (kind != "response.created" or step.calls or step.batch_id)
            ):
                self._finish(key, "failed")
                return False
            if step.response_id:
                self.responses.add(step.response_id)
            step.response_id = rid
            step.awaiting_continuation = False
        if kind == "response.failed":
            self._finish(key, "failed", code=_failure_code(response))
        elif kind in {"response.incomplete", "error"}:
            self._finish(key, kind.removeprefix("response."))
        elif step.batch_id:
            return True
        elif kind in {
            "response.web_search_call.searching",
            "response.web_search_call.completed",
        }:
            self._search(key, step, payload)
        elif kind == "response.output_item.done":
            self._search(key, step, payload)
            if not self._add(step, payload.get("item"), payload.get("output_index")):
                self._finish(key, "failed")
                return False
        elif kind == "response.completed":
            self._search(key, step, payload)
            output = response.get("output", [])
            if not isinstance(output, list) or not all(
                self._add(step, item, i) for i, item in enumerate(output)
            ):
                self._finish(key, "failed")
                return False
            if not step.calls:
                self._finish(key, "completed")
            elif self.steps >= 512:
                self._finish(key, "failed")
            else:
                step.batch_id = secrets.token_hex(16)
                self.emit(
                    ToolBatchRequestedEvent(
                        *self.epochs,
                        step.batch_id,
                        key,
                        step.response_id,
                        self._ordered(step),
                    )
                )
        return True

    @staticmethod
    def _ordered(step: _Step) -> tuple[ToolCall, ...]:
        return tuple(
            call for _, call in sorted(step.calls.values(), key=lambda pair: pair[0])
        )

    def claim(self, batch_id: str, outputs: tuple[ToolOutput, ...]) -> str | None:
        for key, step in self.active.items():
            if (
                step.batch_id == batch_id
                and not step.claimed
                and [c.call_id for c in self._ordered(step)]
                == [o.call_id for o in outputs]
            ):
                step.claimed = True
                return key
        return None

    def continue_step(self, key: str, batch_id: str) -> bool:
        if (
            key not in self.active
            or self.active[key].batch_id != batch_id
            or self.steps >= 512
        ):
            return False
        started_at = self.active[key].started_at
        self._retire(key)
        self.steps += 1
        self.active[key] = _Step(
            None, started_at=started_at, awaiting_continuation=True
        )
        return True
