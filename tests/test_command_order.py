"""Session commands count in the order Discord sent them, however long each one takes."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio

from src.bot.cogs.voice_cog import VoiceCog
from src.config.config import Config
from src.core.preferences import SessionPreferences
from tests.support import probe
from tests.support.commands import Menu, command_bot, text_command
from tests.support.sessions import wait_until
from tests.support.shared_call import ALICE
from tests.support.shared_room import Room

pytestmark = pytest.mark.asyncio
GUILD = 789


# ------------------------------------------------------------------- /connect
class Server:
    """A cog whose sessions only record that they joined."""

    def __init__(self):
        self.guild = SimpleNamespace(id=GUILD)
        self.cog = VoiceCog(MagicMock(), {})
        self.cog.bot.get_guild = lambda _: self.guild
        self.joined = []
        self.teardown = asyncio.Event()

    def session(self, **_):
        session = MagicMock(is_closed=False, end_notice=None)
        session.board.jobs.return_value = ()

        def fence():
            session.is_closed = True

        session.fence_cleanup = session.start_cleanup = fence

        async def initialize(_ctx):
            self.joined.append(session)
            return True

        session.initialize_session = initialize
        session.cleanup = AsyncMock(side_effect=self.teardown.wait)
        return session

    def ctx(self):
        return SimpleNamespace(
            guild=self.guild, author=SimpleNamespace(id=1), send=AsyncMock()
        )

    async def run(self, name):
        ctx = self.ctx()
        command = getattr(self.cog, f"{name}_command").callback
        task = asyncio.create_task(command(self.cog, ctx))
        for _ in range(5):
            await asyncio.sleep(0)
        return task, ctx

    @property
    def sessions(self):
        return probe.cog_sessions(self.cog)


@pytest.fixture
def server():
    server = Server()
    with patch("src.bot.cogs.voice_cog.GuildSession", server.session):
        yield server


def said(ctx):
    return [call.args[0] for call in ctx.send.await_args_list]


@pytest_asyncio.fixture
async def waiting(server):
    """An old session is being torn down, and a /connect waits for that."""
    server.sessions[GUILD] = server.session()
    ending, _ = await server.run("disconnect")
    connect, ctx = await server.run("connect")
    assert not ending.done() and not connect.done()
    return connect, ctx


async def test_a_later_disconnect_cancels_a_waiting_connect(server, waiting):
    connect, ctx = waiting
    disconnect, later = await server.run("disconnect")
    assert disconnect.done() and "Cancelled the unfinished" in said(later)[0]
    server.teardown.set()
    await connect
    assert not server.joined and not server.sessions
    assert "was cancelled" in said(ctx)[0]


async def test_connect_after_that_disconnect_still_joins(server, waiting):
    connect, _ = waiting
    await server.run("disconnect")
    newest, _ = await server.run("connect")
    server.teardown.set()
    await asyncio.gather(connect, newest)
    assert len(server.joined) == 1 and server.sessions
    # The old one took only its own place out: this one may be stopped as well.
    third, ctx = await server.run("connect")
    assert third.done() and "already in a session" in said(ctx)[0]


async def test_only_one_connect_waits(server, waiting):
    connect, _ = waiting
    second, ctx = await server.run("connect")
    assert second.done() and "in progress" in said(ctx)[0]
    server.teardown.set()
    await connect
    assert len(server.joined) == 1


@pytest.mark.parametrize("end", ["removed", "unavailable", "replaced", "unload"])
async def test_a_lost_server_cancels_a_waiting_connect(server, waiting, end):
    connect, _ = waiting
    old = server.guild
    if end == "removed":
        event = server.cog.on_guild_remove(old)
    elif end == "unavailable":
        event = server.cog.on_guild_unavailable(old)
    elif end == "replaced":
        server.guild = SimpleNamespace(id=GUILD)
        event = server.cog.on_connect()
    else:
        event = server.cog.cog_unload()
    event = asyncio.create_task(event)
    await asyncio.sleep(0)
    server.teardown.set()
    await asyncio.gather(connect, event)
    assert not server.joined and not server.sessions


async def test_an_ordinary_reconnect_leaves_a_waiting_connect_alone(server, waiting):
    connect, _ = waiting
    await server.cog.on_connect()
    server.teardown.set()
    await connect
    assert len(server.joined) == 1


async def test_disconnect_while_connect_is_joining_says_what_it_did(server):
    joining = asyncio.Event()

    async def initialize(_ctx):
        joining.set()
        await wait_until(lambda: session.is_closed)
        return False

    session = server.session()
    session.initialize_session = initialize
    server.teardown.set()
    with patch("src.bot.cogs.voice_cog.GuildSession", return_value=session):
        connect, _ = await server.run("connect")
        await joining.wait()
        disconnect, ctx = await server.run("disconnect")
        await asyncio.gather(connect, disconnect)
    assert said(ctx) == ["Cancelled the unfinished `/connect`."]
    assert not server.sessions


# --------------------------------------------------------------- /set and /brain
@pytest_asyncio.fixture
async def room(monkeypatch):
    room = await Room.open(monkeypatch)
    room.session.ai_coordinator.preferences = SessionPreferences("openai-live")
    yield room
    await room.close()


class SlowMenu(Menu):
    """Discord takes our acknowledgement late."""

    def __init__(self, user, *, fails=False):
        super().__init__(user)
        self.go = asyncio.Event()

        async def defer(**_):
            await self.go.wait()
            if fails:
                raise RuntimeError("Unknown interaction")

        self.response.defer.side_effect = defer

    @property
    def public(self):
        """Everybody may read what became of the model they share."""
        (call,) = self.followup.send.await_args_list
        return call.args[0] if call.args else call.kwargs["content"]


async def start(room, bot, menu, name, **options):
    task = asyncio.create_task(menu.invoke(bot, room.session.guild, name, **options))
    await room.settle()
    assert not task.done()
    return task


def model(room):
    return room.session.bot_state.active_ai_provider_name


async def test_an_earlier_set_does_not_undo_a_later_one(room):
    bot = await command_bot(room.session.ai_coordinator.provider_specs, room.session)
    menu = SlowMenu(room.people[ALICE])
    earlier = await start(room, bot, menu, "set", provider_name="gemini-live")
    reply = await text_command(
        bot, room.session.guild, room.people[ALICE], "set", "openai-live"
    )
    assert "already set" in reply.await_args.args[0]
    menu.go.set()
    await earlier
    assert model(room) == "openai-live"
    assert "newer change" in menu.public


async def test_brain_and_set_share_one_order(room, monkeypatch):
    bot = await command_bot(room.session.ai_coordinator.provider_specs, room.session)
    room.session.ai_coordinator.preferences = SessionPreferences("openai-live", "local")
    monkeypatch.setattr(Config, "ALLOWED_USER_IDS", frozenset({ALICE}))
    menu = SlowMenu(room.people[ALICE])
    earlier = await start(room, bot, menu, "brain", mode="cloud")
    await room.session.set_provider(room.ctx, "gemini-live")
    menu.go.set()
    await earlier
    assert model(room) == "gemini-live" and "newer change" in menu.public
    assert room.session.ai_coordinator.preferences.requested_mode == "local"


@pytest.mark.parametrize("args", ["nonsense", "openai-live nonsense"])
async def test_an_invalid_request_replaces_nothing(room, args):
    bot = await command_bot(room.session.ai_coordinator.provider_specs, room.session)
    menu = SlowMenu(room.people[ALICE])
    valid = await start(room, bot, menu, "set", provider_name="gemini-live")
    await text_command(bot, room.session.guild, room.people[ALICE], "set", args)
    menu.go.set()
    await valid
    assert model(room) == "gemini-live"


async def test_a_request_during_a_switch_is_refused_and_replaces_nothing(room):
    await room.click(ALICE)
    old = room.vendor
    old.may_close.clear()
    switch = asyncio.create_task(room.session.set_provider(room.ctx, "gemini-live"))
    await room.settle()
    text = await room.command(
        ALICE, lambda ctx: room.session.set_provider(ctx, "openai-live")
    )
    assert "in progress" in text
    old.may_close.set()
    await switch
    assert model(room) == "gemini-live"


async def test_a_lost_acknowledgement_blocks_nobody(room):
    bot = await command_bot(room.session.ai_coordinator.provider_specs, room.session)
    menu = SlowMenu(room.people[ALICE], fails=True)
    lost = await start(room, bot, menu, "set", provider_name="gemini-live")
    menu.go.set()
    await asyncio.gather(lost, return_exceptions=True)
    assert model(room) == "openai-live"
    await room.session.set_provider(room.ctx, "gemini-live")
    assert model(room) == "gemini-live"


async def test_a_reconnect_during_the_acknowledgement_cancels_the_switch(room):
    bot = await command_bot(room.session.ai_coordinator.provider_specs, room.session)
    menu = SlowMenu(room.people[ALICE])
    switch = await start(room, bot, menu, "set", provider_name="gemini-live")
    await room.session.handle_voice_connection_update(7, None)
    await room.session.handle_voice_connection_update(None, 7)
    menu.go.set()
    await switch
    assert model(room) == "openai-live" and "changed meanwhile" in menu.public


async def test_a_switch_that_breaks_early_does_not_block_the_next_one(room):
    connected = room.session.voice_connection.is_connected
    connected.side_effect = RuntimeError
    with pytest.raises(RuntimeError):
        await room.session.set_provider(room.ctx, "gemini-live")
    connected.side_effect = None
    await room.session.set_provider(room.ctx, "gemini-live")
    assert "switched to" in room.ctx.send.await_args.args[0]
