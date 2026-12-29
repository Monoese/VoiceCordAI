"""Random histories of a session with a shared call, with everything but Discord real.

Three people click, talk, leave and come back while links drop and models change.
After every step: a voice reaches the vendor only with a permit, whoever is shown as
in is heard, and only a short visit can keep a connection without people.
"""

import os
import random

import pytest
from types import SimpleNamespace

from main import VoiceBot
from tests.support.task_threads import message, threads

from tests.support.settings import Scenario
from tests.support import probe
from tests.support.shared_history import PEOPLE, OPERATIONS, History, card_of
from tests.support.shared_room import Room
from tests.support.commands import command_bot, text_command

SEEDS = int(os.environ.get("VCAI_FUZZ_SEEDS", "8"))
START = int(os.environ.get("VCAI_FUZZ_START", "0"))


async def run(seed: int, monkeypatch) -> None:
    rng = random.Random(seed)
    monkeypatch.setattr(Scenario, "ALLOWED_USER_IDS", frozenset(PEOPLE))
    continuing = seed % 8 == 0
    model = "openai-live" if continuing else rng.choice(["openai-live", "gemini-live"])
    room = await Room.open(monkeypatch, model)
    history, done = History(room, rng), []
    monkeypatch.setattr(VoiceBot, "user", SimpleNamespace(id=99))
    failed = seed % 3 == 0
    created = threads(room, fail=failed)
    bot = await command_bot(session=room.session)
    cog = bot.get_cog("VoiceCog")

    async def read():
        return card_of(history)

    room.session.ui_manager.fetch_status_message = read
    try:
        if continuing:  # Randomize around a real second round, not just attempts.
            uid = rng.choice(PEOPLE)
            await history.join(uid)
            await history.task(uid)
            first = await history.runner.started()
            card = room.tasks[0]
            assert card.create_thread.called and bool(created) != failed
            if created:
                await cog.on_message(
                    message(room, created[card.id], "<@99> add detail", 800, uid=uid)
                )
                await room.settle()
                assert len(first.changes) == 1
            first.finish()
            await room.session.board.wait_settled()
            room.clock.advance(4)
            await history.task(uid, resume=True)
            second = await history.runner.started()
            assert second is not first and first.closed
            assert second.request.workspace is first.request.workspace
            assert room.session.board.jobs()[0].label == "Task 1 · Follow-up 1"
        for step in range(60):
            name = rng.choice(
                [
                    *OPERATIONS,
                    "join",
                    "join",
                    "talk",
                    "talk",
                    "break_off",
                    "task",
                    "finish",
                    "disconnect",
                    "thread",
                ]
            )
            if continuing and step == 0:
                name = "disconnect"  # In the middle of a real follow-up.
            done.append(name)
            uid = rng.choice(PEOPLE)
            if name == "thread":
                if created:
                    thread = rng.choice(list(created.values()))
                    text = rng.choice(
                        ["Thanks!", "<@99> Another idea", "hi <@99>", "/help"]
                    )
                    msg = message(room, thread, text, 1000 + step, uid=uid)
                    await cog.on_message(msg)
                    await cog.on_message(msg)
            elif name == "disconnect":
                await history.settled()
                board = room.session.board
                active = [j for j in history.runner.jobs if j.streaming]
                await text_command(
                    bot, room.session.guild, room.people[uid], "disconnect"
                )
                assert (
                    room.session.is_closed
                    and not room.session.consent_registry.snapshot.calls
                )
                assert all(not v.connected and not v.violations for v in room.vendors)
                assert all(j.streaming and not j.abort for j in active)
                tasks = room.tasks
                room = history.room = await Room.open(
                    monkeypatch, rng.choice(["openai-live", "gemini-live"]), rejoin=room
                )
                probe.register_session(cog, room.session)
                room.tasks = tasks
                threads(room, fail=failed, existing=created)
                history.lit.clear()
                room.session.ui_manager.fetch_status_message = read
                assert room.session.board is board and not room.inside
                assert all(j.streaming and not j.abort for j in active)
            else:
                await getattr(history, name)(uid)
            history.check()
            if step % 15 == 14:
                await history.settled()
        await history.settled()
        room.clock.advance(121)
        room.call.tick()
        await history.settled()
        assert not room.call.status.announcing
        assert bool(room.vendor.connected) == bool(room.inside)
        await room.close()
    except BaseException as exc:
        exc.add_note(f"seed={seed} after {done}")
        raise
    finally:
        await bot.remove_cog("VoiceCog")


@pytest.mark.asyncio
async def test_random_histories_of_a_shared_session(monkeypatch):
    for seed in range(START, START + SEEDS):
        with monkeypatch.context() as patch:
            await run(seed, patch)
