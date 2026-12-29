"""Interleave shared calls with delayed Discord and provider operations."""

from __future__ import annotations

import logging
import os
import random

import pytest

from src.ai_services.events import ToolBatchRequestedEvent, ToolOutput
from src.audio.contracts import CallChunk
from tests.support.settings import Scenario
from src.core.consent import ConsentRegistry
from tests.ai_services.fake_live_server import FakeLiveWSServer
from tests.support.live_windows import Window
from tests.support.shared_call import Session, Vendor
from tests.support.shared_room import Room
from tests.support.shared_history import OPERATIONS, PEOPLE, History, card_of

SEEDS = int(os.environ.get("VCAI_FUZZ_SEEDS", "8"))
START = int(os.environ.get("VCAI_FUZZ_START", "0"))  # To split a deep run.
STEPS = 200


class _StateTransitionLogCatcher(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.errors: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        if "StateTransitionError" in msg or "Failed Live BotState sync" in msg:
            self.errors.append(msg)


async def _run_fuzz_seed(seed, monkeypatch):
    rng = random.Random(seed)
    monkeypatch.setattr(Scenario, "ALLOWED_USER_IDS", frozenset(PEOPLE))
    room = await Room.open(monkeypatch)
    game = History(room, rng)
    catcher = _StateTransitionLogCatcher()
    logging.getLogger().addHandler(catcher)
    forgotten = set()
    checked = set()
    gates = []

    async def read():
        return card_of(game)

    def check():
        game.check()
        assert not catcher.errors, (seed, catcher.errors)
        for vendor in room.vendors:
            for session in vendor.sessions:
                if session not in checked:
                    checked.add(session)
                    assert not forgotten.intersection(
                        line.text for line in session.history
                    )
        pool = room.session.live.wake_pool
        if pool:
            snap = room.session.consent_registry.snapshot
            assert all(
                snap.scanner(uid) is scan.grant for uid, scan in pool.scans.items()
            )

    async def release():
        for gate in gates:
            gate.set()
        await game.settled()
        check()

    room.session.ui_manager.fetch_status_message = read
    try:
        uid = PEOPLE[0]
        await game.out_and_back(uid)
        await game.ear_on(uid)
        await game.word(uid)
        await release()
        await room.talk(uid)
        await game.uplink(uid)
        assert room.vendor.sessions[-1].voices == {uid}
        await game.voice_drop(uid)
        old = room.vendor
        await room.command(
            uid, lambda ctx: room.session.set_provider(ctx, "gemini-live")
        )
        assert room.vendor is not old
        for step in range(STEPS):
            uid = rng.choice(PEOPLE)
            op = rng.choice([*OPERATIONS, "join", "word", "clear", "talk", "switch"])
            if op == "clear":
                marker = f"forgotten-{seed}-{step}"
                room.session.conversation_memory.current.record("user", marker)
                forgotten.add(marker)
            if op in ("switch", "reader_dies"):
                await game.vendor_answers(uid)
            if op in ("open_later", "close_later", "discord_later"):
                gates.append(
                    {
                        "open_later": room.vendor.may_open,
                        "close_later": room.vendor.may_close,
                        "discord_later": room.discord,
                    }[op]
                )
            await getattr(game, op)(uid)
            if gates and rng.randrange(3) == 0:
                gates.pop(rng.randrange(len(gates))).set()
            check()
            if step % 40 == 39:
                await release()
        await release()
    finally:
        logging.getLogger().removeHandler(catcher)
        for gate in gates:
            gate.set()
        await room.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("after", [1, 2, 3])
async def test_parallel_gate_close_interleaving(after):
    """Close the real uplink at each possible suspension before response.create."""
    async with FakeLiveWSServer() as server:
        window = Window(server)
        session = await window.open()
        try:
            await server.parallel_cards(3)
            batch = await window.wait_for(ToolBatchRequestedEvent)
            outputs = tuple(ToolOutput(call.call_id, "posted") for call in batch.calls)
            checks = 0

            def gate():
                nonlocal checks
                checks += 1
                if checks == after + 2:  # one claim check followed by one per frame
                    session.gate_close_sync(quarantine=True)
                return True

            assert not await session.submit_tool_outputs(
                batch.batch_id, outputs, can_publish=gate
            )
            await session.close("consent_revoked", quarantine=True)
            assert window.types == ["session.start"] + [
                "response.item.create"
            ] * after + ["session.close"]
        finally:
            await window.provider.aclose()


def test_push_oracle_reports_audio_without_a_grant():
    consent = ConsentRegistry()
    vendor = Vendor(consent)
    session = Session(vendor, 1, (), lambda _: None)
    old = consent.join_call(1)
    chunk = CallChunk(((old.token, b"\x01" * 1920),), 1920, frozenset({old.token}))
    assert session.push(chunk) and not vendor.violations
    consent.leave_call_sync(1)
    consent.join_call(1)
    session.send()
    assert len(vendor.violations) == 1
    session.push(chunk)
    assert len(vendor.violations) == 2
    session.gate_close_sync()
    assert not session.push(chunk.without(old.token))
    assert vendor.violations[-1] == "push after gate"


@pytest.mark.asyncio
async def test_guild_session_seeded_interleaving_invariants(
    monkeypatch: pytest.MonkeyPatch,
):
    for seed in range(START, START + SEEDS):
        with monkeypatch.context() as patch:
            await _run_fuzz_seed(seed, monkeypatch=patch)
