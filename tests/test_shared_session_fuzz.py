"""Random histories of a session with a shared call, with everything but Discord real.

Three people click, talk, leave and come back while links drop and models change.
After every step: a voice reaches the vendor only with a permit, whoever is shown as
in is heard, and only a short visit can keep a connection without people.
"""

import os
import random

import pytest

from src.config.config import Config
from tests.support.shared_history import PEOPLE, OPERATIONS, History, card_of
from tests.support.shared_room import Room

SEEDS = int(os.environ.get("VCAI_FUZZ_SEEDS", "8"))
START = int(os.environ.get("VCAI_FUZZ_START", "0"))


async def run(seed: int, monkeypatch) -> None:
    rng = random.Random(seed)
    monkeypatch.setattr(Config, "ALLOWED_USER_IDS", frozenset(PEOPLE))
    continuing = seed % 8 == 0
    model = "openai-live" if continuing else rng.choice(["openai-live", "gemini-live"])
    room = await Room.open(monkeypatch, model)
    history, done = History(room, rng), []

    async def read():
        return card_of(history)

    room.session.ui_manager.fetch_status_message = read
    try:
        if continuing:  # Randomize around a real second round, not just attempts.
            uid = rng.choice(PEOPLE)
            await history.join(uid)
            await history.task(uid)
            first = await history.runner.started()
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
                ]
            )
            done.append(name)
            await getattr(history, name)(rng.choice(PEOPLE))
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


@pytest.mark.asyncio
async def test_random_histories_of_a_shared_session(monkeypatch):
    for seed in range(START, START + SEEDS):
        with monkeypatch.context() as patch:
            await run(seed, patch)
