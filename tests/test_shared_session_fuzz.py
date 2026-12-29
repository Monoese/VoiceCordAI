"""Random histories of a session with a shared call, with everything but Discord real.

Three people click, talk, leave and come back while links drop and models change.
After every step: a voice reaches the vendor only with a permit, whoever is shown as
in is heard, and only a short visit can keep a connection without people.
"""

import asyncio
import os
import random
from types import SimpleNamespace

import pytest

from src.bot.session.live_policy import LiveWindowState
from src.config.config import Config
from tests.support.fake_runner import FakeRunner
from tests.support.shared_call import ALICE, BOB, CAROL
from tests.support.shared_room import NAMES, Room

SEEDS = int(os.environ.get("VCAI_FUZZ_SEEDS", "8"))
START = int(os.environ.get("VCAI_FUZZ_START", "0"))
PEOPLE = ALICE, BOB, CAROL


async def _fails():
    raise OSError("no route")


class History:
    def __init__(self, room: Room, rng: random.Random) -> None:
        self.room, self.rng = room, rng
        self.lit: set[int] = set()  # Whose 👂 the card shows.
        self.clicks: list = []
        self.runner = FakeRunner()

    async def task(self, uid, *, resume=False):
        if self.room.inside and self.room.vendor.capabilities.announces_results:
            board = self.room.session.board
            board.runner = self.runner
            key = f"Job {len(self.runner.jobs)}"
            if board.sleeping() and (resume or self.rng.choice([True, False])):
                board.tell(
                    self.rng.choice(board.sleeping()),
                    key,
                    by=self.room.people[uid],
                    source_id=key,
                )
            else:
                board.submit(key, key, fresh_speech=True)
            await self.room.settle()

    async def finish(self, uid):
        if running := [job for job in self.runner.jobs if job.streaming]:
            self.rng.choice(running).finish()
            await self.room.settle()
            self.room.call.tick()
            await self.room.settle()

    async def join(self, uid):
        self.clicks.append(await self.room.click(uid))

    async def leave(self, uid):
        await self.room.click(uid, "Leave")
        assert uid not in self.room.inside

    async def ear_on(self, uid):
        self.lit.add(uid)
        await self.room.ear(uid)

    async def ear_off(self, uid):
        self.lit.discard(uid)
        await self.room.ear(uid, False)

    async def word(self, uid):
        await self.room.say_alexa(uid)

    async def talk(self, uid):
        await self.room.talk(*self.rng.sample(PEOPLE, self.rng.randint(1, 3)))

    async def wait(self, uid):
        await self.room.let(self.rng.choice([1, 5, 31, 125]))

    async def hangup(self, uid):
        await self.room.command(uid, self.room.session.live.hangup_live_window)
        assert uid not in self.room.inside

    async def clear(self, uid):
        before = self.room.inside
        await self.room.command(uid, self.room.session.live.clear_history)
        # They stay, unless the vendor refuses the new connection.
        assert self.room.inside == before or self.room.vendor.error

    async def clear_reactions(self, uid):
        self.lit.clear()
        await self.room.session.handle_reactions_cleared(None)

    async def out_and_back(self, uid):
        await self.room.leave_voice(uid)
        assert uid not in self.room.inside
        await self.room.talk(uid, frames=4)
        await self.room.leave_voice(uid, back=True)

    async def voice_drop(self, uid):
        session = self.room.session
        await session.handle_voice_connection_update(7, None)
        assert not self.room.inside
        await self.room.talk(uid, frames=4)
        assert "Discord reconnects" in (await self.room.click(uid)).answer
        await session.handle_voice_connection_update(None, 7)

    async def reread(self, uid):
        await self.room.session.reconcile_after_gateway_reset()

    async def unreadable(self, uid):
        """A quick recovery of the gateway, but the reactions cannot be read."""
        room, ui = self.room, self.room.session.ui_manager
        read, ui.fetch_status_message = ui.fetch_status_message, _fails
        room.session.links.gateway_lost()
        told = len(room.told)
        await room.session.reconcile_after_gateway_reset()
        ui.fetch_status_message = read
        for text in room.told[told:]:
            assert not (room.inside and "Call ended" in text)

    async def reader_dies(self, uid):
        """And `/set` with the same model starts it again, on the same card."""
        room = self.room
        await self.vendor_answers(uid)
        room.session.live.mixer.close()
        await room.settle()
        assert not room.inside
        name, card = room.session.ai_coordinator.active_spec.name, room.cards[-1]
        await room.command(uid, lambda c: room.session.set_provider(c, name))
        assert room.cards[-1] is card and room.session.flags.reader_ok

    async def uplink(self, uid):
        for session in tuple(self.room.vendor.connected):
            session.send()  # What was queued goes out only with a permit.

    async def open_later(self, uid):
        self.room.vendor.may_open.clear()

    async def close_later(self, uid):
        self.room.vendor.may_close.clear()

    async def discord_later(self, uid):
        self.room.discord.clear()

    async def discord_answers(self, uid):
        self.room.discord.set()
        await self.room.settle()

    async def vendor_answers(self, uid):
        self.room.vendor.may_open.set()
        self.room.vendor.may_close.set()

    async def refuse(self, uid):
        self.room.vendor.error = self.rng.choice([None, OSError("no route")])

    async def break_off(self, uid):
        for session in tuple(self.room.vendor.connected):
            session.hang_up(self.rng.choice(["expired", "error", "disconnect"]))

    async def drop_and_recover(self, uid):
        room = self.room
        await self.vendor_answers(uid)
        room.vendor.error = None
        await room.settle()
        for session in tuple(room.vendor.connected):
            session.hang_up("disconnect")
        await room.settle()
        if room.inside:
            assert not any(p.connected for p in room.call.status.people)
            await room.talk(uid)
            await room.let(5)

    async def switch(self, uid):
        room = self.room
        # Include a replacement while the old socket is still opening or closing.
        before, card = room.session.consent_registry.snapshot, room.cards[-1]
        target = self.rng.choice(["openai-live", "gemini-live"])
        # Let the old connection answer the close while the command waits.
        asyncio.get_running_loop().call_soon(room.vendor.may_close.set)
        await room.command(uid, lambda c: room.session.set_provider(c, target))
        assert room.cards == [card]
        snap = room.session.consent_registry.snapshot
        assert snap.grants == before.grants
        assert all(before.calls.get(uid) is grant for uid, grant in snap.calls.items())
        if before.calls and room.vendor.error is None and room.session.flags.reader_ok:
            assert snap.calls == before.calls

    def check(self) -> None:
        room = self.room
        snap = room.session.consent_registry.snapshot
        assert set(snap.calls) == room.inside
        assert set(snap.grants) <= self.lit
        for vendor in room.vendors:
            assert not vendor.violations
        assert sum(len(v.connected) for v in room.vendors) <= 1
        if room.call.status.announcing:
            assert not room.inside
            for session in room.vendor.connected:
                assert not session.voices
        said = [
            line
            for vendor in room.vendors
            for session in vendor.sessions
            for line in session.announcements
        ]
        assert len(said) == len(set(said))
        mixer = room.session.live.mixer
        for uid in room.inside:
            assert mixer is not None and mixer.hears(uid, snap.calls[uid].token)

    async def settled(self) -> None:
        """Given time and a vendor that answers, nothing hangs."""
        await self.vendor_answers(0)
        await self.discord_answers(0)
        for delay in (1, 2, 4):
            if not self.room.call.status.reconnecting:
                break
            await self.room.let(delay)
        await asyncio.wait_for(self.room.session.wait_quiescent(), 2)
        await self.room.settle()
        self.check()
        state = self.room.call.state
        wanted = bool(self.room.inside) or self.room.call.status.announcing
        assert (state is LiveWindowState.ACTIVE) is wanted
        assert len(self.room.vendor.connected) == wanted
        for click in self.clicks:
            assert click.task.done() and click.answer
        self.clicks.clear()
        assert all(person.connected for person in self.room.call.status.people)
        for uid, name in NAMES.items():
            assert (name in self.room.listed) is (uid in self.room.inside)


OPERATIONS = [
    name
    for name, member in vars(History).items()
    if asyncio.iscoroutinefunction(member) and name != "settled"
]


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


def card_of(history):
    async def users(type=None):
        for uid in sorted(history.lit):
            yield SimpleNamespace(id=uid)

    ear = SimpleNamespace(
        emoji=Config.REACTION_GRANT_CONSENT, burst_count=0, users=users
    )
    return SimpleNamespace(id=history.room.cards[-1].id, reactions=[ear])


@pytest.mark.asyncio
async def test_random_histories_of_a_shared_session(monkeypatch):
    for seed in range(START, START + SEEDS):
        with monkeypatch.context() as patch:
            await run(seed, patch)
