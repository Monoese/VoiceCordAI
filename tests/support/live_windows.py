"""Shared OpenAI Live loopback window harness for provider and e2e tests."""

from __future__ import annotations

import asyncio
from types import MappingProxyType
from unittest.mock import Mock

from src.ai_services.events import (
    AttemptCancelSignal,
    ContinuityPlan,
    WindowOwner,
)
from src.ai_services.providers.openai_live.provider import OpenAILiveProvider
from src.audio.contracts import OutputPort, PlaybackStreamHandle
from tests.support.providers import openai_live_settings

OWNER = WindowOwner(321, 123456789, "owner", "ptt", 10, 1, "v1")
FRESH_PLAN = ContinuityPlan("fresh")


class Window:
    def __init__(self, server):
        self.server = server
        self.config = openai_live_settings(
            websocket_base_url=server.base_url,
            websocket_connection_options=MappingProxyType(
                {"proxy": None, "close_timeout": 1}
            ),
            safety_hmac_key=b"test-secret",
            model="gpt-live-1.1",
            speech_eagerness="",
            voice="marin",
            backend_model="gpt-6-luna",
            backend_reasoning_effort="low",
            instructions="Be helpful",
            acknowledgement_delay_ms=123,
            enable_web_search=True,
            tools=(),  # Isolate the search-only wire fixture from registry defaults.
            log_provider_content=False,
            close_timeout_s=1,
        )
        self.output = Mock(spec=OutputPort)
        self.output.begin.side_effect = lambda stream, fmt, profile: (
            PlaybackStreamHandle(stream, 1, fmt, profile)
        )
        self.events = []
        self.changed = asyncio.Event()
        self.signal = AttemptCancelSignal()
        self.provider = None

    def emit(self, event):
        self.events.append(event)
        self.changed.set()

    def of_type(self, cls):
        return [event for event in self.events if isinstance(event, cls)]

    async def wait_for(self, cls, count=1):
        async with asyncio.timeout(3):
            while len(self.of_type(cls)) < count:
                self.changed.clear()
                await self.changed.wait()
        return self.of_type(cls)[count - 1]

    async def open(self, plan=FRESH_PLAN, ready=None):
        if self.provider is None:
            self.provider = OpenAILiveProvider(self.output, self.config)
        return await self.provider.open_window(
            window_epoch=45,
            continuity=plan,
            output=self.output,
            events=self.emit,
            owner=OWNER,
            cancel_signal=self.signal,
            on_ready_check=ready,
        )

    @property
    def types(self):
        return [frame["type"] for frame in self.server.frames]
