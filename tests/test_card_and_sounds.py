"""The card must reflect the current call even when Discord is slow."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from tests.support.inputs import Server
from tests.support.shared_room import EAR

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def server(monkeypatch):
    server = await Server.open(monkeypatch)
    yield server
    await server.close()


async def test_the_card_says_when_a_switch_keeps_people_from_speaking(server):
    """And a switch that outlives its session reports no success."""
    session, ui = server.session, server.session.ui_manager
    adding, added = asyncio.Event(), asyncio.Event()

    refresh = ui.refresh_controls

    async def refresh_slow():
        adding.set()
        await added.wait()
        await refresh()

    for ends in (False, True):
        ui.standby_message.reactions.clear()
        adding.clear()
        added.clear()
        ui.refresh_controls = refresh_slow
        ctx = SimpleNamespace(send=AsyncMock(), author=server.room.ctx.author)
        switch = asyncio.create_task(session.set_provider(ctx, "gemini-live"))
        await asyncio.wait_for(adding.wait(), 2)
        card = ui.get_message_content()
        assert "Switching to" in card and "Ready" not in card
        if ends:
            session.fence_cleanup()
        added.set()
        await switch
        assert ctx.send.await_count == (0 if ends else 1)
        if not ends:
            await server.settle()
            assert "Ready" in server.room.card
            await session.set_provider(server.room.ctx, "openai-live")


async def test_switch_during_reaction_restoration_keeps_the_ear(server):
    session, card = server.session, server.session.ui_manager.standby_message
    await session.set_provider(server.room.ctx, "gemini-live")
    card.reactions.clear()
    adding, added = asyncio.Event(), asyncio.Event()

    async def add(emoji):
        if emoji == EAR:
            adding.set()
            await added.wait()
        card.reactions.append(emoji)

    async def remove(emoji, _whose):
        if emoji in card.reactions:
            card.reactions.remove(emoji)

    card.add_reaction = AsyncMock(side_effect=add)
    card.remove_reaction = AsyncMock(side_effect=remove)
    restoring = asyncio.create_task(server.reaction("on_raw_reaction_clear"))
    await asyncio.wait_for(adding.wait(), 2)
    await session.set_provider(server.room.ctx, "openai-live")
    added.set()
    await restoring
    assert card.reactions == [EAR]
