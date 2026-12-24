"""A fully received reply keeps playing when its provider replaces the socket."""

import base64
from unittest.mock import MagicMock

import discord
import pytest

from src.ai_services.providers.gemini.event_handler import (
    GeminiEventHandlerAdapter,
    TurnEndEvent,
    TurnMessageEvent,
    TurnStartEvent,
)
from src.ai_services.providers.openai.event_mapper import OpenAIEventHandlerAdapter
from src.audio.output import OutputController

OWNER = object()
FORMAT = (24000, 1)
SPEECH = b"\x11\x22" * 24000  # One second, far more than has been played.


class Gemini:
    def __init__(self, output):
        self.adapter = GeminiEventHandlerAdapter(output, FORMAT)

    async def reply(self, *, finished: bool) -> None:
        self.adapter.mark_turn_requested(OWNER)
        await self.adapter.dispatch_event(TurnStartEvent(turn_id="t"))
        message = MagicMock(data=SPEECH)
        message.server_content.interrupted = False
        await self.adapter.dispatch_event(TurnMessageEvent(message=message))
        if finished:
            await self.adapter.dispatch_event(TurnEndEvent(turn_id="t"))

    async def interrupt(self) -> None:
        stream = self.adapter.suppress_owner(OWNER)
        assert stream is not None
        await self.adapter.clear_turn_playback(stream)


class OpenAI:
    def __init__(self, output):
        self.adapter = OpenAIEventHandlerAdapter(output, FORMAT)

    async def reply(self, *, finished: bool) -> None:
        ids = {"response_id": "r", "item_id": "i", "content_index": 0}
        self.adapter.register_pending_turn("t", owner_key=OWNER)
        delta = base64.b64encode(SPEECH).decode()
        await self.adapter.dispatch_event(
            {"type": "response.output_audio.delta", "delta": delta, **ids}
        )
        if finished:
            await self.adapter.dispatch_event(
                {"type": "response.output_audio.done", **ids}
            )

    async def interrupt(self) -> None:
        snapshot = self.adapter.suppress_owner(OWNER)
        assert snapshot is not None and snapshot.stream_id is not None
        assert snapshot.item_id is None  # The new socket cannot truncate it.
        await self.adapter.clear_snapshot(snapshot)


@pytest.fixture
def output():
    guild = MagicMock(spec=discord.Guild, id=1, voice_client=None)
    return OutputController(guild, loop=MagicMock(time=lambda: 0.0))


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", [Gemini, OpenAI])
async def test_finished_reply_survives_rotation_and_can_still_be_stopped(
    provider, output
):
    backend = provider(output)
    await backend.reply(finished=True)
    for _ in range(2):  # Once as the old socket closes, once as the new one opens.
        await backend.adapter.reset_for_new_socket()
    assert output.snapshot().queued_ms > 0

    await backend.interrupt()
    assert output.snapshot().queued_ms == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", [Gemini, OpenAI])
@pytest.mark.parametrize("finished", [False, True])
async def test_unfinished_reply_or_disposed_provider_stops_at_once(
    provider, finished, output
):
    backend = provider(output)
    await backend.reply(finished=finished)
    assert output.snapshot().queued_ms > 0
    await backend.adapter.reset_for_new_socket(keep_finished=not finished)
    assert output.snapshot().queued_ms == 0
