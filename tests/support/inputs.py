"""Everything that reaches a session from outside, and what it does to other people.

Each input runs through its real entry point: a command through discord.py, an event
through the cog's listener, a button through its view. `test_every_input.py` finds the
inputs in the source and fails if one has no driver here.
"""

from __future__ import annotations

import inspect
import json
import pkgutil
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import discord
from discord.ext import commands

import src.bot
from main import VoiceBot
from src.ai_services import local_tools
from src.ai_services.events import (
    DelegationStartedEvent,
    ToolBatchRequestedEvent,
    ToolCall,
)
from src.audio.wakeword import WakeWordPool
from src.bot.cogs.voice_cog import CancelPicker
from tests.support.settings import Scenario
from src.config.config import Config
from tests.support.commands import command_bot, text_command
from tests.support.fake_runner import FakeRunner
from tests.support.sessions import Click, wait_until
from tests.support.shared_call import ALICE, BOB
from tests.support.shared_room import EAR, Room

BOT = 99
BOTH = frozenset({ALICE, BOB})
ONLY_BOB = frozenset({BOB})
NOBODY: frozenset[int] = frozenset()


class Server:
    """A cog with one session. Alice does something; Bob and Carol are there too."""

    @classmethod
    async def open(cls, monkeypatch, *, owner=ALICE) -> Server:
        server = cls()
        server.room = room = await Room.open(monkeypatch, owner=owner, tasks=True)
        server.session = session = room.session
        session.guild.get_channel_or_thread = lambda _: room.text
        room.text.fetch_message = AsyncMock(side_effect=server.fetch_card)
        # Task commands need a list of trusted people, and a host for the tasks.
        monkeypatch.setattr(Scenario, "ALLOWED_USER_IDS", frozenset(room.people))
        monkeypatch.setattr(Scenario, "TASK_APPROVAL", "off")
        session.board.runner = FakeRunner()
        monkeypatch.setattr(VoiceBot, "user", SimpleNamespace(id=BOT))
        server.guild = session.guild  # What discord.py has in its cache.
        monkeypatch.setattr(VoiceBot, "get_guild", lambda _self, _id: server.guild)
        session.bot.get_guild = lambda _id: server.guild
        server.bot = await command_bot(session=session)
        server.cog = server.bot.get_cog("VoiceCog")
        await server.cog.on_ready()
        return server

    async def fetch_card(self, _id):
        """The card as Discord has it: with the reactions people put there."""
        card = self.session.ui_manager.standby_message

        async def users(ids):
            for uid in ids:
                yield SimpleNamespace(id=uid)

        reactions = [
            SimpleNamespace(
                emoji=emoji, burst_count=0, users=lambda type, ids=ids: users(ids)
            )
            for emoji, ids in self.room.lit.items()
        ]
        return SimpleNamespace(
            id=card.id,
            jump_url=card.jump_url,
            channel=card.channel,
            reactions=reactions,
            edit=card.edit,
            delete=card.delete,
            add_reaction=card.add_reaction,
            remove_reaction=card.remove_reaction,
        )

    async def close(self) -> None:
        await self.bot.remove_cog("VoiceCog")
        await self.room.close()

    # ------------------------------------------------------------ what is true
    @property
    def over(self) -> bool:
        return self.session.is_closed

    @property
    def inside(self) -> set[int]:
        return self.room.inside if self.session.live.desk is not None else set()

    async def settle(self) -> None:
        await self.session.wait_quiescent()
        await self.room.settle()

    # --------------------------------------------------------- what people do
    async def command(self, name: str, args: str = "") -> None:
        guild, alice = self.session.guild, self.room.people[ALICE]
        await text_command(self.bot, guild, alice, name, args)
        assert self.bot.dispatch.call_args.args[0] == "command_completion"

    async def event(self, name: str, *args) -> None:
        (listener,) = (f for n, f in self.cog.get_listeners() if n == name)
        await listener(*args)

    async def reaction(self, name: str, emoji: str | None = None, uid=ALICE) -> None:
        for each in [emoji] if emoji else [EAR]:
            if "clear" in name:
                self.room.lit[each].clear()
            elif name.endswith("add"):
                self.room.lit[each].add(uid)
            else:
                self.room.lit[each].discard(uid)
        payload = SimpleNamespace(
            guild_id=self.session.guild.id,
            channel_id=self.room.text.id,
            message_id=self.session.ui_manager.get_message_id(),
            user_id=uid,
            emoji=emoji,
            member=self.room.people[uid],
        )
        await self.event(name, payload)

    async def move(self, member, before: int | None, after: int | None) -> None:
        def at(channel):
            place = channel and SimpleNamespace(id=channel)
            if channel == self.room.channel.id:
                place = self.room.channel
            return SimpleNamespace(channel=place, mute=False, deaf=False)

        who = SimpleNamespace(id=member, guild=self.session.guild, bot=member == BOT)
        await self.event("on_voice_state_update", who, at(before), at(after))

    async def task(self, name: str = "Compare the files"):
        accepted, _ = self.session.board.submit(name, name, fresh_speech=True)
        assert accepted
        await wait_until(
            lambda: len(self.room.tasks) == self.session.board.jobs()[-1][0]
        )
        return self.room.tasks[-1]

    async def calls_a_tool(self, name: str, **arguments) -> None:
        call = ToolCall(name + json.dumps(arguments), name, json.dumps(arguments))
        window = self.room.vendor.sessions[-1]
        events = window.events
        epochs = window.window_epoch, window.socket_epoch
        events(DelegationStartedEvent(*epochs, "turn", "turn", "responses", 0))
        events(ToolBatchRequestedEvent(*epochs, "batch", "turn", "turn", (call,)))
        await self.settle()


@dataclass(frozen=True)
class Input:
    """What Alice starts with it, and what is left. By default: nothing, and all.

    A driver also checks that its input had its effect.
    """

    drive: Callable[[Server], Awaitable[object]]
    joins: bool = False  # Alice is in the shared call then.
    words: frozenset[int] = BOTH  # Whose "Alexa", said before it, still counts.
    call: frozenset[int] = BOTH  # Who is still in the shared call.
    audience: frozenset[int] = BOTH  # Who still hears a result after joining by word.
    ends_session: bool = False
    needs_connection: bool = False  # Only a connected model can do it.


# ------------------------------------------------------------------- drivers
def command(name: str, args: str = ""):
    return lambda server: server.command(name, args)


async def set_model(server: Server) -> None:
    await server.command("set", "gemini-live")


async def set_brain(server: Server, via: str = "brain") -> None:
    await server.command(via, "cloud")


async def cancel_task(server: Server, number="1") -> None:
    await server.task()
    await server.command("cancel", number)
    await wait_until(lambda: not server.session.board.jobs())


def lose_access(event):
    async def drive(s):
        member = SimpleNamespace(guild=s.guild, id=ALICE)
        with patch.object(Scenario, "ALLOWED_USER_IDS", frozenset({BOB})):
            if event == "on_member_update":
                await s.event(event, member, member)
            else:
                await s.event(event, member)

    return drive


async def leave_and_return(server: Server) -> None:
    here = server.room.channel.id
    await server.move(ALICE, here, None)
    await server.move(ALICE, None, here)


async def bot_loses_voice(server: Server) -> None:
    connected = server.session.voice_connection.is_connected
    here = server.room.channel.id
    connected.return_value = False
    await server.move(BOT, here, None)
    connected.return_value = True
    await server.move(BOT, None, here)


async def bot_is_moved(server: Server) -> None:
    await server.move(BOT, server.room.channel.id, 55)


def reaction(name: str, emoji: str | None = None):
    return lambda server: server.reaction(name, emoji)


async def ear_added(server: Server) -> None:
    await server.reaction("on_raw_reaction_add", EAR)


def channel_gone(name: str):
    async def drive(server: Server) -> None:
        room, guild = server.room, server.session.guild
        payload = {
            "on_guild_channel_delete": SimpleNamespace(id=room.text.id, guild=guild),
            "on_raw_thread_delete": SimpleNamespace(
                guild_id=guild.id, thread_id=room.text.id
            ),
        }
        await server.event(name, payload.get(name, guild))

    return drive


def card_deleted(name: str):
    async def drive(server: Server) -> None:
        card = server.session.ui_manager.get_message_id()
        payload = SimpleNamespace(
            guild_id=server.session.guild.id,
            channel_id=server.room.text.id,
            message_id=card,
            message_ids={card},
        )
        await server.event(name, payload)

    return drive


async def press_join(server: Server) -> None:
    await server.room.click(ALICE, "Join")


async def press_leave(server: Server) -> None:
    await server.room.click(ALICE, "Leave")


def press_on_task(label: str, *, approval: bool):
    async def drive(server: Server) -> None:
        if approval:
            Scenario.TASK_APPROVAL = "owner"  # `Server.open` puts it back.
            card = await server.task()
        else:
            card = await server.task()
        await Click(server.room.people[ALICE]).press(card, label)
        if label == "Run":
            await server.session.board.runner.started()
        else:
            await wait_until(lambda: not server.session.board.jobs())

    return drive


async def choose_task(server: Server, number="2") -> None:
    await server.task()
    await server.task("Compare the folders")
    picker = CancelPicker(server.session.board)
    (menu,) = picker.children
    with patch.object(type(menu), "values", [number]):
        await menu.callback(Click(server.room.people[ALICE]))
    await wait_until(
        lambda: len(server.session.board.jobs()) == (0 if number == "all" else 1)
    )


async def alexa(server: Server) -> None:
    await server.reaction("on_raw_reaction_add", EAR)
    await server.room.say_alexa(ALICE)


async def call_word(server: Server) -> None:
    await server.room.click(ALICE)
    await server.room.say_alexa(ALICE)
    assert ALICE in server.inside


async def leave_call(server: Server) -> None:
    session = server.room.vendor.sessions[-1]
    session.request("earlier")
    session.answered("earlier")
    await call_word(server)
    await server.room.talk(ALICE, frames=32)
    await server.calls_a_tool("leave_call")
    assert ALICE not in server.inside


async def detector_failed(server: Server) -> None:
    await server.reaction("on_raw_reaction_add", EAR)
    pool = server.session.live.wake_pool
    pool.remove_user(ALICE)  # The real one lets go of it before it reports.
    grant = server.session.consent_registry.snapshot.grants[ALICE]
    pool.on_detector_failed(ALICE, grant.token)
    await server.settle()
    assert "can’t detect" in server.room.told[-1]


async def show_text(server: Server) -> None:
    posts = server.room.text.send.await_count
    await server.calls_a_tool("show_text", title="A", text="B")
    assert server.room.text.send.await_count == posts + 1


async def task(server: Server) -> None:
    await server.command("task", "Count files")
    job = await server.session.board.runner.started()
    assert job.request.text == "Count files"


async def say(server: Server) -> None:
    await server.command("say", "Hello")
    assert server.room.vendor.sessions[-1].messages == ["Hello"]


async def give_ai(server: Server) -> None:
    from tests.support.task_threads import message

    target = message(server.room, server.room.text, "Read this", 702, uid=BOB)
    click = task_click(server)
    await server.cog.give_to_ai(click, target)
    assert "Sent to the call" in click.answer
    assert "Read this" in server.room.vendor.sessions[-1].messages[-1]


async def tell(server: Server) -> None:
    await server.task()
    await server.command("tell", "1 Use blue")
    await check_change(server)


def task_reply(server: Server, target: int, message_id=900):
    return SimpleNamespace(
        guild=server.session.guild,
        channel=server.room.text,
        created_at=discord.utils.utcnow(),
        author=server.room.people[ALICE],
        webhook_id=None,
        type=discord.MessageType.reply,
        reference=SimpleNamespace(
            type=discord.MessageReferenceType.default, message_id=target, resolved=None
        ),
        id=message_id,
        content="Use blue",
        attachments=[],
        reply=AsyncMock(),
    )


async def new_mention(server: Server) -> None:
    from tests.support.task_threads import message

    msg = message(server.room, server.room.text, f"<@{BOT}> Count", 918)
    await server.event("on_message", msg)
    assert (await server.session.board.runner.started()).request.text == "Count"


async def reply_mention(server: Server) -> None:
    from tests.support.task_threads import message

    msg = message(server.room, server.room.text, f"<@{BOT}> Count", 919, 701)
    msg.reference.resolved = None
    await server.event("on_message", msg)
    assert msg.reply.called and not server.session.board.jobs()


async def give_pi(server: Server) -> None:
    from tests.support.task_threads import message
    from tests.support.fake_runner import runner

    target = message(server.room, server.room.text, "Review me", 701, uid=BOB)
    board = server.session.board
    board.runner.workspace = runner(Config.PI_WORKDIR).workspace
    click = task_click(server)
    await server.cog.give_to_pi(click, target)
    modal = click.response.send_modal.await_args.args[0]
    with patch.object(type(modal.text), "value", "Review"):
        await modal.on_submit(task_click(server, 951))
    assert (await board.runner.started()).request.text == "Review"


async def mention(server: Server) -> None:
    from tests.support.task_threads import message, threads

    created = threads(server.room)
    await server.command("task", "Count files")
    await server.session.board.runner.started()
    thread = next(iter(created.values()))
    await server.event(
        "on_message", message(server.room, thread, f"<@{BOT}> Use blue", 910, uid=ALICE)
    )
    await check_change(server)


async def reply(server: Server) -> None:
    card = await server.task()
    await server.event("on_message", task_reply(server, card.id))
    await check_change(server)


def settings_action(label: str, action: str = "submit"):
    from tests.support.settings_ui import panel, press, form, submit

    async def drive(server: Server) -> None:
        board = server.session.board
        board.settings.database = MagicMock()
        uid = board.settings.owner_id
        p = await panel(server.bot, server.guild, uid)
        if action in {"open", "confirm"}:
            prompt = await press(p, "Open to everyone")
            assert "Pi turns off" in prompt.answer
            if action == "confirm":
                assert "open now" in (await press(prompt, "Confirm")).answer
            return
        modal = await form(p, label)
        if action == "retry":
            invalid = await submit(p, modal, LIVE_NO_REPLY_SECONDS="oops")
            modal = await form(invalid, "Edit again")
        if action == "apply":
            receipt = await submit(p, modal, STYLE=["Shorter"])
            assert "Applied" in (await press(receipt, "Apply now")).answer
        else:
            response = await submit(p, modal)
            assert (
                "Nothing changed" in response.answer
                or "Nothing saved" in response.answer
            )

    return drive


def task_click(server: Server, source=950, uid=ALICE):
    click = Click(server.room.people[uid])
    click.channel = server.room.text
    click.channel_id = click.channel.id
    click.guild = server.guild
    click.response.is_done = lambda: (
        click.response.defer.called or click.response.send_message.called
    )
    click.id = source
    click.response.send_modal = AsyncMock()
    return click


def answer(via: str):
    async def drive(server: Server) -> None:
        await server.task()
        job = await server.session.board.runner.started()
        request = job.tool(
            question="Which color?",
            **({"options": ["Use blue", "Red"]} if via == "option" else {}),
        )
        await wait_until(lambda: len(server.room.tasks) == 2)
        question = server.room.tasks[-1]
        click = task_click(server)
        if via == "reply":
            await server.event("on_message", task_reply(server, question.id))
        elif via == "option":
            await click.press(question, "1")
        elif via == "skip":
            await click.press(question, "Skip")
            assert "did not answer" in await request
            return
        else:
            await click.press(question, "Answer publicly")
            modal = click.response.send_modal.await_args.args[0]
            if via == "open":
                assert "Task 1" in modal.title and "Public" in modal.title
                return
            with patch.object(type(modal.answer), "value", "Use blue"):
                await modal.on_submit(task_click(server, 951))
        assert await request == "Use blue"
        assert not job.changes

    return drive


def continuation(via: str):
    async def drive(server: Server) -> None:
        card = await server.task()
        board = server.session.board
        (await board.runner.started()).finish()
        await board.wait_settled()
        server.room.clock.advance(4)
        result = server.room.tasks[-1]
        if via == "reply":
            for target in (card, result):
                message = task_reply(server, target.id)
                await server.event("on_message", message)
                assert "Continue" in message.reply.await_args.args[0]
            assert not board.jobs()
            return
        if via == "tell":
            await server.command("tell", "1 Use blue")
        else:
            click = task_click(server)
            if via == "keep":
                await click.press(result, "Keep")
                await task_click(server, 951).press(result, "Stop keeping")
                return
            await click.press(result, "Continue")
            modal = click.response.send_modal.await_args.args[0]
            if via == "open":
                assert "Task 1" in modal.title and "Follow-up 1" in modal.title
                return
            with patch.object(type(modal.text), "value", "Use blue"):
                await modal.on_submit(task_click(server, 951))
        assert (await board.runner.started()).request.text == "Use blue"

    return drive


async def check_change(server: Server) -> None:
    job = await server.session.board.runner.started()
    await wait_until(lambda: job.changes)
    assert job.changes == ["Change 1 to this task:\nUse blue"]


async def fresh_speech(server: Server) -> None:
    """A model only gets a task from new words, so somebody says some first."""
    await server.room.talk(*server.inside, frames=60)


async def tell_task(server: Server) -> None:
    await server.task()
    await fresh_speech(server)
    await server.calls_a_tool("tell_task", number=1, text="Use blue")
    await check_change(server)


async def voice_cancel(server: Server) -> None:
    await server.task()
    server.room.clock.advance(4)
    await fresh_speech(server)
    await server.calls_a_tool("cancel_task", number=1)
    assert "Stopping task" in server.room.vendor.sessions[-1].replies[-1]


async def read_task(server: Server) -> None:
    await server.task()
    await server.calls_a_tool("read_task", number=1)
    result = server.room.vendor.sessions[-1].replies[-1]
    assert "Compare the files" in result


async def run_task(server: Server) -> None:
    await fresh_speech(server)
    await server.calls_a_tool("run_task", text="Compare")
    assert len(server.session.board.jobs()) == 1


def new_connection(name: str):
    """After READY discord.py has a new object for every server."""

    async def drive(server: Server) -> None:
        server.guild = SimpleNamespace(id=server.guild.id, voice_client=None)
        await server.event(name)

    return drive


# --------------------------------------------------------------------- the list
KEEPS_THE_CALL = {"words": NOBODY}  # The connection is replaced.
STOPS_ALICE = {"words": ONLY_BOB, "call": ONLY_BOB}
STOPS_ALL = {"words": NOBODY, "call": NOBODY}
ENDS = {**STOPS_ALL, "ends_session": True, "audience": NOBODY}

INPUTS: dict[str, Input] = {
    # Commands
    "/connect": Input(command("connect")),
    "/disconnect": Input(command("disconnect"), **ENDS),
    "/set": Input(set_model, **KEEPS_THE_CALL),
    "/set (tasks only)": Input(
        lambda server: set_brain(server, "set"), **KEEPS_THE_CALL
    ),
    "/brain": Input(set_brain, **KEEPS_THE_CALL),
    "/clear": Input(command("clear"), audience=NOBODY, **KEEPS_THE_CALL),
    "/hangup": Input(command("hangup"), audience=ONLY_BOB, **STOPS_ALICE),
    "/cancel": Input(cancel_task),
    "/cancel (all)": Input(lambda s: cancel_task(s, "all")),
    "/task": Input(task),
    "/say": Input(say, needs_connection=True),
    "/say (Give to AI)": Input(give_ai, needs_connection=True),
    "/tell": Input(tell),
    "on_message": Input(reply),
    "on_message (task thread mention)": Input(mention),
    "on_message (a task question)": Input(answer("reply")),
    "Question.answer": Input(answer("open")),
    "Question.skip": Input(answer("skip")),
    "Choice": Input(answer("option")),
    "AnswerModal": Input(answer("submit")),
    "/settings": Input(command("settings")),
    "PiForm": Input(settings_action("Pi")),
    "AccessForm": Input(settings_action("Access")),
    "AccessForm (open confirmation)": Input(settings_action("Access", "open")),
    "VoiceForm": Input(settings_action("Voice")),
    "VoiceForm (Apply now)": Input(
        settings_action("Voice", "apply"), needs_connection=True, **KEEPS_THE_CALL
    ),
    "AccessForm (confirm)": Input(settings_action("Access", "confirm")),
    "TimersForm": Input(settings_action("Auto-leave")),
    "TimersForm (edit again)": Input(settings_action("Auto-leave", "retry")),
    "/help": Input(command("help")),
    # Reactions on the card
    "on_raw_reaction_add 👂": Input(ear_added),
    "on_raw_reaction_remove 👂": Input(
        reaction("on_raw_reaction_remove", EAR), words=ONLY_BOB, audience=ONLY_BOB
    ),
    "on_raw_reaction_clear": Input(
        reaction("on_raw_reaction_clear"),
        words=NOBODY,
        audience=NOBODY,
    ),
    "on_raw_reaction_clear_emoji 👂": Input(
        reaction("on_raw_reaction_clear_emoji", EAR), words=NOBODY, audience=NOBODY
    ),
    # Buttons and menus
    "CallButtons.join_button": Input(press_join, joins=True),
    "CallButtons.leave_button": Input(press_leave, audience=ONLY_BOB, **STOPS_ALICE),
    "BoardCard.run": Input(press_on_task("Run", approval=True)),
    "BoardCard.reject": Input(press_on_task("Reject", approval=True)),
    "BoardCard.cancel": Input(press_on_task("Cancel", approval=False)),
    "Continue.keep": Input(continuation("keep")),
    "Continue.resume": Input(continuation("open")),
    "TaskModal": Input(continuation("submit")),
    "TaskModal (Give to Pi)": Input(give_pi),
    "on_message (new task)": Input(new_mention),
    "on_message (reply materials)": Input(reply_mention),
    "on_message (finished)": Input(continuation("reply")),
    "/tell (finished)": Input(continuation("tell")),
    "CancelPicker.choose": Input(choose_task),
    "CancelPicker.choose (all)": Input(lambda s: choose_task(s, "all")),
    # Voice, the card and the gateway
    "on_member_update": Input(lose_access("on_member_update"), **STOPS_ALICE),
    "on_member_remove": Input(lose_access("on_member_remove"), **STOPS_ALICE),
    "on_guild_role_delete": Input(lose_access("on_guild_role_delete"), **STOPS_ALICE),
    "on_voice_state_update (a person)": Input(leave_and_return, **STOPS_ALICE),
    "on_voice_state_update (the bot is away)": Input(bot_loses_voice, **STOPS_ALL),
    "on_voice_state_update (the bot is moved)": Input(bot_is_moved, **ENDS),
    "on_guild_remove": Input(channel_gone("on_guild_remove"), **ENDS),
    "on_guild_join": Input(lambda s: s.event("on_guild_join", s.guild)),
    "on_guild_available": Input(lambda s: s.event("on_guild_available", s.guild)),
    "on_guild_unavailable": Input(channel_gone("on_guild_unavailable"), **ENDS),
    "on_guild_channel_delete": Input(channel_gone("on_guild_channel_delete"), **ENDS),
    "on_raw_thread_delete": Input(channel_gone("on_raw_thread_delete"), **ENDS),
    "on_raw_message_delete": Input(card_deleted("on_raw_message_delete"), **ENDS),
    "on_raw_bulk_message_delete": Input(
        card_deleted("on_raw_bulk_message_delete"), **ENDS
    ),
    "on_disconnect": Input(lambda server: server.event("on_disconnect")),
    "on_connect": Input(new_connection("on_connect"), **ENDS),
    "on_ready": Input(new_connection("on_ready"), **ENDS),
    "on_resumed": Input(lambda server: server.event("on_resumed")),
    # From the detector's thread
    "WakeWordPool.on_detected": Input(alexa, joins=True),
    "WakeWordPool.on_detected (call)": Input(call_word, joins=True),
    "leave_call": Input(
        leave_call, needs_connection=True, audience=ONLY_BOB, **STOPS_ALICE
    ),
    "WakeWordPool.on_detector_failed": Input(detector_failed, words=ONLY_BOB),
    # What the model asks for
    "show_text": Input(show_text, needs_connection=True),
    "run_task": Input(run_task, needs_connection=True),
    "tell_task": Input(tell_task, needs_connection=True),
    "cancel_task": Input(voice_cancel, needs_connection=True),
    "read_task": Input(read_task, needs_connection=True),
}


# -------------------------------------------------------------- what there is
def _reactions(name: str) -> list[str]:
    if name == "on_raw_reaction_clear" or not name.startswith("on_raw_reaction"):
        return [name]
    kinds = [getattr(Config, k) for k in vars(Config) if k.startswith("REACTION_")]
    return [f"{name} {emoji}" for emoji in kinds]


def _subclasses(*bases: type) -> set[type]:
    found = {c for base in bases for c in base.__subclasses__()}
    return found | _subclasses(*found) if found else found


def inputs_in_the_source() -> set[str]:
    """Commands, listeners, buttons, menus, detector callbacks and model tools.

    It cannot see a new branch in an old listener, nor a handler set on the bot itself.
    """
    for module in pkgutil.walk_packages(src.bot.__path__, "src.bot."):
        import_module(module.name)
    found: set[str] = set()
    for cog in _subclasses(commands.Cog):
        if cog.__module__.startswith("src."):
            found.update(f"/{command.name}" for command in cog.__cog_commands__)
            for name, _ in cog.__cog_listeners__:
                found.update(_reactions(name))
    found.update(
        button.__name__
        for button in _subclasses(discord.ui.Button)
        if button.__module__.startswith("src.") and "callback" in vars(button)
    )
    # Also a modal, which has no method per field: its name alone then has to be listed.
    for view in _subclasses(discord.ui.View, discord.ui.LayoutView, discord.ui.Modal):
        if view.__module__.startswith("src."):
            if issubclass(view, discord.ui.Modal):
                found.add(view.__name__)
            found.update(
                f"{view.__name__}.{name}"
                for name, member in vars(view).items()
                if hasattr(member, "__discord_ui_model_type__")
            )
    found.update(
        f"WakeWordPool.{name}"
        for name in inspect.signature(WakeWordPool).parameters
        if name.startswith("on_")
    )
    found.update(
        tool["name"]
        for tool in vars(local_tools).values()
        if isinstance(tool, dict) and tool.get("type") == "function"
    )
    return found


def driven(key: str) -> str:
    """The input a driver is for. `(…)` tells apart what one listener does."""
    return key.partition(" (")[0]
