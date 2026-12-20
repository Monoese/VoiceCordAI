"""Call-only, non-blocking function transport. No client delegation API on its wire."""

import copy
from dataclasses import dataclass
import json

from src.ai_services.events import ToolBatchRequestedEvent, ToolCall
from tests.support.live_harness import FakeProvider, FakeSession, LIVE_CAPS


@dataclass(frozen=True)
class FunctionCall:
    id: str
    name: str
    args: dict


@dataclass(frozen=True)
class FunctionResponse:
    id: str
    output: str
    behavior: str
    scheduling: str


class CallOnlySession(FakeSession):
    def __init__(self, provider, emit, **kwargs):
        super().__init__(provider, **kwargs)
        self.emit = emit
        self.responses = []
        self.invalid_calls = []
        self.batches = {}
        self.behaviors = {}

    def request(self, *calls):
        batch = calls[0].id
        converted = tuple(ToolCall(c.id, c.name, json.dumps(c.args)) for c in calls)
        self.batches[batch] = tuple(c.id for c in calls)
        for call in calls:
            self.behaviors[call.id] = (
                "NON_BLOCKING" if call.name in {"run_task", "post_card"} else "BLOCKING"
            )
        self.emit(
            ToolBatchRequestedEvent(
                self.window_epoch, self.socket_epoch, batch, None, None, converted
            )
        )

    async def submit_tool_outputs(self, batch_id, outputs, *, can_publish):
        if not can_publish():
            return False
        assert not self.gated
        assert self.batches.pop(batch_id) == tuple(o.call_id for o in outputs)
        self.responses.append(
            tuple(
                FunctionResponse(
                    o.call_id,
                    o.output,
                    self.behaviors.pop(o.call_id),
                    o.urgency.upper(),
                )
                for o in outputs
            )
        )
        return True

    async def append_commentary(self, *args, **kwargs):
        self.invalid_calls.append("commentary")
        raise AssertionError

    async def append_thinking(self, *args, **kwargs):
        self.invalid_calls.append("thinking")
        raise AssertionError

    def finish_client_delegation(self, *args, **kwargs):
        self.invalid_calls.append("client_finish")
        raise AssertionError


class CallOnlyProvider(FakeProvider):
    capabilities = copy.replace(
        LIVE_CAPS,
        delegation_modes=frozenset({"cloud", "local"}),
        local_task_ingress="tool_call",
    )

    async def open_window(self, **kwargs):
        self.calls.append(kwargs)
        session = CallOnlySession(
            self,
            kwargs["events"],
            window_epoch=kwargs["window_epoch"],
            session_id="fake",
            owner=kwargs["owner"],
            stored=False,
        )
        self.sessions.append(session)
        return session
