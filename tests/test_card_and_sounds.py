"""The card and the sounds say how the turn is now, not how it was when news left."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio

from src.bot.session import link_recovery
from src.bot.session.live_policy import LiveWindowState
from src.bot.state import BotStateEnum
from src.config.config import Config
from tests.support import probe
from tests.support.inputs import Server
from tests.support.live_sessions import ask, live_session, open_call
from tests.support.sessions import wait_until
from tests.support.shared_call import ALICE, BOB
from tests.support.shared_room import EAR, MIC

pytestmark = pytest.mark.asyncio
S = LiveWindowState


class Stage:
    def __init__(self, session, provider):
        self.session, self.provider = session, provider
        self.sounds: list[tuple[str, LiveWindowState | None]] = []
        session.voice_connection.audio_playback_manager.overlay_cue = self._play

    def _play(self, sound: str) -> bool:
        turns = self.session.live.turns
        self.sounds.append((sound, turns and turns.state))
        return True

    @property
    def state(self) -> LiveWindowState:
        return self.session.live.turns.state

    @property
    def ai(self) -> str:
        card = self.session.ui_manager.get_message_content()
        return next(line for line in card.splitlines() if line.startswith("- **AI**"))

    async def reach(self, state: LiveWindowState) -> None:
        await wait_until(lambda: self.state is state)

    async def turn(self) -> None:
        for _ in range(5):
            await asyncio.sleep(0)


@pytest_asyncio.fixture
async def stage(monkeypatch):
    monkeypatch.setattr(Config, "LIVE_READY_CUE", True)
    session, provider = await live_session()
    session.guild.get_member = lambda uid: SimpleNamespace(
        id=uid, display_name={ALICE: "Alice", BOB: "Bob"}[uid], name=str(uid), roles=[]
    )
    session.voice_connection.current_channel.return_value.voice_states = {
        ALICE: None,
        BOB: None,
    }
    yield Stage(session, provider)
    provider.may_close.set()
    provider.resolve_all()
    await session.cleanup()


@pytest_asyncio.fixture
async def server(monkeypatch):
    server = await Server.open(monkeypatch, manual=False)
    yield server
    await server.close()


async def test_the_card_names_whoever_has_the_turn_while_an_action_is_slow(stage):
    session = stage.session
    call = await open_call(session, stage.provider, ALICE)
    assert "In a call" in stage.ai and "Alice" in stage.ai
    await ask(session, call, ALICE)
    async with probe.action_lock(session):
        assert "Answering" in stage.ai
        session.live.handle_pushtotalk_reaction(BOB, True)
        assert "Bob" in stage.ai and "Alice" not in stage.ai
        await wait_until(lambda: stage.provider.pending)
        await stage.turn()
        assert stage.state is S.OPENING
        assert "Connecting" in stage.ai and "Bob" in stage.ai
        assert "Alice" not in stage.ai


async def test_ready_sounds_only_while_the_turn_is_ready(stage):
    """The news that it was ready used to wait for the lock, and then play too late."""
    session, provider = stage.session, stage.provider
    provider.may_close.clear()
    session.live.handle_pushtotalk_reaction(ALICE, True)
    await wait_until(lambda: provider.pending)
    await stage.turn()
    async with probe.action_lock(session):
        provider.resolve_all()
        await stage.reach(S.ACTIVE)
        await stage.turn()
        session.live.stop_user_sync(ALICE)
        assert stage.state is S.CLOSING
        await stage.turn()
    await stage.turn()
    assert all(state is S.ACTIVE for name, state in stage.sounds if name != "live_end")
    provider.may_close.set()
    await stage.reach(S.STANDBY)
    await session.wait_quiescent()
    assert "Not connected" in stage.ai


async def test_each_turn_starts_and_ends_with_one_sound(stage):
    session, provider = stage.session, stage.provider
    for _ in range(2):
        await open_call(session, provider, ALICE)
        await session.handle_pushtotalk_reaction(ALICE, False)
        session.live.stop_user_sync(ALICE)
        await stage.reach(S.STANDBY)
        await session.wait_quiescent()
    assert [name for name, _ in stage.sounds] == ["live_start", "live_end"] * 2


async def test_a_new_speaker_takes_over_without_an_end_sound(stage):
    session, provider = stage.session, stage.provider
    call = await open_call(session, provider, ALICE)
    await ask(session, call, ALICE)
    await open_call(session, provider, BOB)
    assert [name for name, _ in stage.sounds] == ["live_start", "live_start"]


async def test_a_lost_connection_ends_a_turn_without_a_sound(stage):
    """Nobody would hear it now, and later it would be about something long over."""
    session, provider = stage.session, stage.provider
    await open_call(session, provider, ALICE)
    stage.sounds.clear()
    session.voice_connection.is_connected.return_value = False
    async with probe.action_lock(session):
        lost = asyncio.create_task(session.handle_voice_connection_update(7, None))
        await stage.reach(S.STANDBY)
        await stage.turn()
        assert stage.sounds == []
    await lost
    assert session.bot_state.current_state is BotStateEnum.CONNECTION_ERROR
    assert "connection problem" in session.ui_manager.get_message_content()
    session.voice_connection.is_connected.return_value = True
    await session.handle_voice_connection_update(None, 7)
    await session.wait_quiescent()
    assert session.bot_state.current_state is BotStateEnum.STANDBY
    assert "Not connected" in stage.ai
    session.live.mics_off([ALICE])
    assert "dropped" in session.ui_manager.get_message_content()
    assert stage.sounds == []


async def test_a_turn_that_lost_its_model_is_off_the_card_at_once(stage):
    session, provider = stage.session, stage.provider
    await open_call(session, provider, ALICE)
    provider.may_close.clear()
    ending = asyncio.create_task(session.live.teardown_live_mode())
    await stage.turn()
    assert not ending.done()
    assert "Alice" not in stage.ai and "Not connected" in stage.ai
    provider.may_close.set()
    await ending
    assert "Not connected" in stage.ai


@pytest.mark.parametrize("lost", ["gateway", "reader"])
async def test_a_turn_that_ends_while_people_can_still_hear_me_says_so(
    stage, lost, monkeypatch
):
    monkeypatch.setattr(link_recovery, "GATEWAY_GRACE_S", 0)
    session = stage.session
    await open_call(session, stage.provider, ALICE)
    if lost == "gateway":
        session.links.gateway_lost()
    else:
        session.deps.on_reader_stopped()
    await stage.reach(S.STANDBY)
    await session.wait_quiescent()
    assert [name for name, _ in stage.sounds] == ["live_start", "live_end"]


async def test_a_mic_somebody_left_on_does_not_hide_how_the_last_call_ended(stage):
    session, provider = stage.session, stage.provider
    await session.handle_pushtotalk_reaction(BOB, True)
    await wait_until(lambda: provider.pending)
    provider.fail_all()
    await stage.reach(S.STANDBY)
    card = session.ui_manager.get_message_content()
    assert "still on for Bob" in card and "**Last call**" in card
    del session.voice_connection.current_channel.return_value.voice_states[BOB]
    card = session.ui_manager.get_message_content()
    assert "still on" not in card and "**Last call**" in card


async def test_a_link_that_is_back_at_once_brings_no_late_sound(stage):
    session = stage.session
    await open_call(session, stage.provider, ALICE)
    stage.sounds.clear()
    await session.handle_voice_connection_update(7, None)
    await session.handle_voice_connection_update(None, 7)
    await stage.reach(S.STANDBY)
    await session.wait_quiescent()
    assert stage.sounds == []


async def test_a_session_that_ends_invites_nobody_to_speak(stage):
    session = stage.session
    await open_call(session, stage.provider, ALICE)
    session.ui_manager.schedule_update = MagicMock()
    session.fence_cleanup()
    await stage.turn()
    session.ui_manager.schedule_update.assert_not_called()


async def test_the_card_says_when_a_switch_keeps_people_from_speaking(server):
    """And a switch that outlives its session reports no success."""
    session, ui = server.session, server.session.ui_manager
    adding, added = asyncio.Event(), asyncio.Event()

    async def add(emoji):
        adding.set()
        await added.wait()
        ui.standby_message.reactions.append(emoji)

    for ends in (False, True):
        adding.clear()
        added.clear()
        ui.standby_message.add_reaction = AsyncMock(side_effect=add)
        ctx = SimpleNamespace(send=AsyncMock())
        switch = asyncio.create_task(session.set_provider(ctx, "openai"))
        await asyncio.wait_for(adding.wait(), 2)
        card = ui.get_message_content()
        assert "Switching to another model" in card and "waiting for" not in card
        if ends:
            session.fence_cleanup()
        added.set()
        await switch
        assert ctx.send.await_count == (0 if ends else 1)
        if not ends:
            await server.settle()
            assert "waiting for" in server.room.card
            await session.set_provider(server.room.ctx, "openai-live")


async def test_a_model_change_while_reactions_come_back_leaves_no_wrong_mic(server):
    session, card = server.session, server.session.ui_manager.standby_message
    for slow in (EAR, MIC):
        await session.set_provider(server.room.ctx, "openai")
        card.reactions.clear()
        adding, added = asyncio.Event(), asyncio.Event()

        async def add(emoji, slow=slow, adding=adding, added=added):
            if emoji == slow:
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
