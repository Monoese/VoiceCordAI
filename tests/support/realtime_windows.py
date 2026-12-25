"""One Realtime window against the loopback server, for the adapter tests."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from unittest.mock import Mock

from src.ai_services.events import AttemptCancelSignal, TranscriptDeltaEvent
from src.ai_services.providers.openai_realtime.config import OpenAIRealtimeSettings
from src.ai_services.providers.openai_realtime.provider import OpenAIRealtimeProvider
from src.audio.contracts import OutputPort, PlaybackStreamHandle
from src.config.config import Config
from tests.ai_services.fake_openai_realtime_server import RealtimeServer
from tests.support.live_windows import FRESH_PLAN, OWNER

PCM = b"\x01\x02" * 960
FORMAT = {"type": "audio/pcm", "rate": 24000}
UPDATE = "session.update"
APPEND = "input_audio_buffer.append"
COMMIT = "input_audio_buffer.commit"
CREATE = "response.create"


class Window:
    def __init__(self, server):
        self.server = server
        self.config = replace(
            OpenAIRealtimeSettings.from_config(), websocket_base_url=server.url
        )
        self.provider = None
        self.signal = AttemptCancelSignal()
        self.events = []
        self.changed = asyncio.Event()
        self.output = Mock(spec=OutputPort)
        self.output.stream_overflowed.return_value = False
        self.output.get_played_ms.return_value = 40
        self.output.flush.side_effect = lambda handle: self.output.get_played_ms(
            handle.stream_id
        )
        self.output.begin.side_effect = self.begin
        self.output.enqueue.side_effect = self.record
        self.output.end_stream.side_effect = self.record

    def begin(self, stream, fmt, *, profile):
        handle = PlaybackStreamHandle(
            stream, self.output.begin.call_count, fmt, profile
        )
        self.output.snapshot.return_value.active_handle = handle
        return handle

    def record(self, event, *args):
        self.events.append(event)
        self.changed.set()

    def of(self, kind):
        return [event for event in self.events if isinstance(event, kind)]

    async def wait(self, kind, count=1):
        async with asyncio.timeout(3):
            while len(self.of(kind)) < count:
                self.changed.clear()
                await self.changed.wait()
        return self.of(kind)[count - 1]

    @property
    def history(self):
        return [(event.role, event.delta) for event in self.of(TranscriptDeltaEvent)]

    async def open(self, *, manual=True, plan=FRESH_PLAN, ready=None):
        self.provider = OpenAIRealtimeProvider(self.output, self.config)
        return await self.provider.open_window(
            window_epoch=17,
            continuity=plan,
            output=self.output,
            events=self.record,
            owner=OWNER if manual else replace(OWNER, consent_source="wake_word"),
            cancel_signal=self.signal,
            on_ready_check=ready,
        )

    async def commit(self):
        session = await self.open()
        for _ in range(3):
            assert session.push(PCM)
        assert session.end_utterance()
        await self.server.wait_frames(5)
        assert self.server.types == [UPDATE, APPEND, APPEND, APPEND, COMMIT]
        return session

    async def answering(self):
        session = await self.commit()
        await self.server.committed()
        await self.server.wait_frames(6)
        assert self.server.types[-1] == CREATE
        await self.server.created()
        return session


@asynccontextmanager
async def realtime_window(monkeypatch):
    monkeypatch.setattr(Config, "OPENAI_API_KEY", "offline-key")
    monkeypatch.setattr(Config, "OPENAI_REALTIME_MODEL_NAME", "gpt-realtime-2.1-mini")
    monkeypatch.setattr(Config, "LIVE_VOICE", "cedar")
    monkeypatch.setattr(Config, "SYSTEM_INSTRUCTION", "Speak briefly")
    async with RealtimeServer() as server:
        window = Window(server)
        try:
            yield window
        finally:
            if window.provider:
                await window.provider.aclose()
