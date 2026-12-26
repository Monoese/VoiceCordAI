"""Offline Live session gate contract, independent of provider start and wire formats."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.ai_services.providers.gemini_live.session import GeminiLiveWindowSession
from src.ai_services.providers.openai_live.session import OpenAILiveWindowSession
from src.audio.contracts import OutputProfile, PlaybackStreamHandle
from tests.support.live_harness import FakeOutput
from tests.support.providers import gemini_live_settings, openai_live_settings


def openai_session(preroll_ms, **kwargs):
    return OpenAILiveWindowSession(
        config=openai_live_settings(preroll_max_ms=preroll_ms),
        routing_mode="disabled",
        **kwargs,
    )


def gemini_session(preroll_ms, **kwargs):
    client = SimpleNamespace(aio=SimpleNamespace(interactions=MagicMock()))
    return GeminiLiveWindowSession(
        config=gemini_live_settings(preroll_max_ms=preroll_ms), client=client, **kwargs
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("make_session", "extra"),
    [(openai_session, {"stored": False}), (gemini_session, {})],
)
@pytest.mark.parametrize("quarantine", [False, True])
@pytest.mark.parametrize(
    "preroll_ms, capacity", [(4000, 314), (10000, 314), (10001, 315)]
)
async def test_live_session_gate(make_session, extra, quarantine, preroll_ms, capacity):
    output = FakeOutput()
    output.flush = MagicMock()
    session = make_session(
        preroll_ms,
        window_epoch=1,
        socket_epoch=1,
        output=output,
        events=MagicMock(),
        on_settled=MagicMock(),
        **extra,
    )
    # Open just the gate. No SDK connection or writer can consume the burst.
    uplink = session._uplink
    assert not session.push(b"closed")
    assert uplink.activate()
    assert not session.push(b"not started")
    uplink.mark_started()
    assert all(session.push(b"frame") for _ in range(capacity))
    assert not session.push(b"full")
    handle = PlaybackStreamHandle("live", 1, (24000, 1), OutputProfile.LIVE)
    session._output_handle = handle
    session.gate_close_sync(quarantine=quarantine)
    session.gate_close_sync()
    output.flush.assert_called_once_with(handle)
    assert await uplink.next_chunk() is None
    if quarantine:
        session.activate()
        assert not uplink.is_open
        assert not session.push(b"quarantined")
    result = await session.close("disconnect")
    assert result.quarantined is quarantine
    session.activate()
    assert not uplink.is_open
    assert not session.push(b"settled")
    output.flush.assert_called_once_with(handle)
