"""Seeded interleaving fuzz for ``GuildSession`` (Turn and Live modes).

Drives real ``BotState`` + ``StateTransitionValidator``, ``ConsentRegistry``,
``ConversationMemory``, and (Live variant) ``LiveWindowRuntime`` with fake
network/audio edges and event-gated async operations released in random order.

Phase 5 acceptance rule: this file must pass across the ``GuildSession`` split
with no edits to its test bodies; any internal wiring lives in
``tests/support/probe.py``.
"""

from __future__ import annotations

import asyncio
import logging
import os
import random
from collections import Counter
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.ai_services.events import TranscriptDeltaEvent, WindowStartedEvent
from src.ai_services.interface import TurnSendResult
from src.bot.session.guild_session import GuildSession
from src.bot.session.live_window import LiveWindowState
from src.bot.state import BotStateEnum
from src.config.config import Config
from src.exceptions import StateTransitionError
from tests.support import probe
from tests.support.live_harness import FakeClock, FakeProvider, chunk
from tests.support.providers import spec, specs
from tests.support.sessions import PCM, fake_turn_provider

SEEDS = int(os.environ.get("VCAI_FUZZ_SEEDS", "8"))
STEPS = 200
USERS = (1, 2, 3)


def _reaction_with_users(emoji: str, user_ids: set[int]):
    snapshot = sorted(user_ids)

    async def _users():
        for uid in snapshot:
            yield SimpleNamespace(id=uid)

    return SimpleNamespace(emoji=emoji, users=_users)


class _StateTransitionLogCatcher(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.errors: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        if "StateTransitionError" in msg or "Failed Live BotState sync" in msg:
            self.errors.append(msg)


async def _run_fuzz_seed(
    seed: int,
    *,
    mode: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = random.Random(seed)
    monkeypatch.setattr(Config, "MAX_RECORDING_SECONDS", 3600)
    monkeypatch.setattr(Config, "LIVE_READY_CUE", False)

    clock = FakeClock()
    pumps: list = []
    probe.patch_fuzz_edges(monkeypatch, clock, pumps)

    guild = MagicMock()
    guild.id = 1000 + seed
    guild.voice_client = None
    members = {
        uid: SimpleNamespace(id=uid, display_name=f"User{uid}", name=f"User{uid}")
        for uid in USERS
    }
    guild.get_member = MagicMock(side_effect=lambda uid: members.get(uid))

    bot = MagicMock()
    bot.user = SimpleNamespace(id=9999)

    gates: list[asyncio.Event] = []
    draining = [False]
    turn_violations: list[str] = []
    live_providers: list[FakeProvider] = []

    # Shared model of Discord voice channel & status card reactions.
    present_users: set[int] = set(USERS)
    voice_channel = SimpleNamespace(id=7, voice_states={uid: None for uid in USERS})
    model_ear: set[int] = set()
    model_mic: set[int] = set()
    revoked_wake_users: set[int] = set()
    # Users whose remove/clear is in flight (ref-counted so overlapping ops don't clobber).
    inflight_ear_removals: Counter[int] = Counter()
    inflight_mic_removals: Counter[int] = Counter()
    reconcile_fail_next = [False]

    def _sync_voice_states() -> None:
        voice_channel.voice_states = {uid: None for uid in present_users}

    def _make_gated_turn_provider(name: str):
        mgr = fake_turn_provider()

        async def _send_audio_turn(audio_data: bytes, should_abort=None, **_kwargs):
            if not draining[0]:
                gate = asyncio.Event()
                gates.append(gate)
                await gate.wait()
            if should_abort is not None and should_abort():
                return TurnSendResult.ABORTED
            # Verify no unconsented wake-word turn uploads past the gate.
            snap = consent.snapshot
            for sub, _task in list(probe.turn_tasks(session).values()):
                if sub.method is not None and sub.method.value == "wake_word":
                    grant = snap.grants.get(sub.user_id)
                    if sub.session_id in probe.uploading_sessions(session) and (
                        grant is None
                        or grant.token != sub.consent_token
                        or grant.disclosure_epoch != snap.disclosure_epoch
                    ):
                        turn_violations.append(
                            f"seed={seed}: unconsented wake upload for user {sub.user_id} on {name}"
                        )
            return TurnSendResult.SENT

        mgr.send_audio_turn = AsyncMock(side_effect=_send_audio_turn)
        return mgr

    def _make_live_provider():
        p = FakeProvider(consent)
        live_providers.append(p)
        return p

    factories = specs(
        spec("openai", factory=lambda **_: _make_gated_turn_provider("openai")),
        spec("gemini", factory=lambda **_: _make_gated_turn_provider("gemini")),
    )
    if mode == "live":
        factories["openai-live"] = spec(
            "openai-live", factory=lambda **_: _make_live_provider()
        )

    session = GuildSession(guild, bot, factories)
    consent = probe.consent(session)
    memory = probe.conversation_memory(session)
    state = probe.bot_state(session)

    # Wire fake edges on the session.
    session.voice_connection.is_connected = MagicMock(return_value=True)
    session.voice_connection.current_channel = MagicMock(return_value=voice_channel)
    session.voice_connection.start_listening = MagicMock(return_value=True)
    session.voice_connection.stop_listening = MagicMock()
    session.voice_connection.stop_playback = MagicMock()
    session.send_notice = AsyncMock()
    status_msg = MagicMock()
    status_msg.edit = AsyncMock()
    status_msg.delete = AsyncMock()
    status_msg.add_reaction = AsyncMock()
    session.ui_manager.standby_message = status_msg
    session.ui_manager.finish_disclosure_rebuild = AsyncMock(return_value=True)
    session.ui_manager.restore_reactions = AsyncMock()
    orig_detach = session.ui_manager.detach_for_disclosure

    def _tracked_detach(new_version: str):
        revoked_wake_users.update(consent.snapshot.grants)
        model_ear.clear()
        model_mic.clear()
        return orig_detach(new_version)

    session.ui_manager.detach_for_disclosure = _tracked_detach

    async def _fetch_status():
        if reconcile_fail_next[0]:
            reconcile_fail_next[0] = False
            raise RuntimeError("transient gateway error")
        return SimpleNamespace(
            reactions=[
                _reaction_with_users(Config.REACTION_GRANT_CONSENT, model_ear),
                _reaction_with_users(Config.REACTION_TRIGGER_PTT, model_mic),
            ]
        )

    session.ui_manager.fetch_status_message = AsyncMock(side_effect=_fetch_status)

    async def _gated_convert(*_args, **_kwargs):
        if not draining[0]:
            gate = asyncio.Event()
            gates.append(gate)
            await gate.wait()
        return PCM

    probe.audio_processor(session).convert = AsyncMock(side_effect=_gated_convert)

    await state.set_state(BotStateEnum.STANDBY)
    if mode == "turn":
        session.ai_coordinator.active_ai_service_manager = _make_gated_turn_provider(
            "openai"
        )
        await state.set_active_ai_provider_name("openai")
        probe.install_sink(
            session, MagicMock(stop_and_get_audio=MagicMock(return_value=PCM))
        )
    else:
        initial_live = _make_live_provider()
        session.ai_coordinator.active_ai_service_manager = initial_live
        await state.set_active_ai_provider_name("openai-live")
        consent.advance_disclosure_epoch("live.v1")
        ctx_init = SimpleNamespace(send=AsyncMock(), channel=MagicMock())
        # Initialize Live mode cleanly via public switch from Turn -> Live.
        session.ai_coordinator.active_ai_service_manager = _make_gated_turn_provider(
            "openai"
        )
        await state.set_active_ai_provider_name("openai")
        consent.advance_disclosure_epoch("turn.v1")
        probe.install_sink(
            session, MagicMock(stop_and_get_audio=MagicMock(return_value=PCM))
        )
        await session.set_provider(ctx_init, "openai-live")

    log_catcher = _StateTransitionLogCatcher()
    root_logger = logging.getLogger("src.bot")
    root_logger.addHandler(log_catcher)

    active_op_tasks: set[asyncio.Task] = set()
    op_exceptions: list[BaseException] = []
    stale_tokens: dict[int, int] = {}

    def _spawn(coro) -> asyncio.Task:
        t = asyncio.create_task(coro)
        active_op_tasks.add(t)

        def _done(done_task: asyncio.Task) -> None:
            active_op_tasks.discard(done_task)
            if not done_task.cancelled():
                exc = done_task.exception()
                if exc is not None:
                    op_exceptions.append(exc)

        t.add_done_callback(_done)
        return t

    def _release_one_gate() -> None:
        open_gates = [g for g in gates if not g.is_set()]
        if open_gates:
            rng.choice(open_gates).set()
        for p in live_providers:
            if p.pending:
                if rng.random() < 0.8:
                    p.resolve_all()
                else:
                    p.fail_all()

    def _release_all_gates() -> None:
        for g in gates:
            g.set()
        for p in live_providers:
            if p.pending:
                p.resolve_all()

    def _check_invariants(step: int, *, quiescent: bool = False) -> None:
        tag = f"mode={mode} seed={seed} step={step}"
        # 1. No unconsented turn uploads or Live pushes.
        assert not turn_violations, f"{tag}: {turn_violations}"
        for p in live_providers:
            assert not p.violations, f"{tag}: Live push violations {p.violations}"
            for sess in p.sessions:
                assert sess.push_after_gate == 0, (
                    f"{tag}: push_after_gate on {sess.session_id}"
                )

        # 2. Permits subset of model mic; grants subset of model ear (allowing in-flight removals).
        snap = consent.snapshot
        inflight_mic = {u for u, c in inflight_mic_removals.items() if c > 0}
        inflight_ear = {u for u, c in inflight_ear_removals.items() if c > 0}
        assert set(snap.permits) <= (model_mic | inflight_mic), (
            f"{tag}: permits={set(snap.permits)} not <= model_mic={model_mic} | {inflight_mic}"
        )
        assert set(snap.grants) <= (model_ear | inflight_ear), (
            f"{tag}: grants={set(snap.grants)} not <= model_ear={model_ear} | {inflight_ear}"
        )

        # 3. Every BotState transition was legal.
        for exc in op_exceptions:
            if isinstance(exc, StateTransitionError):
                raise AssertionError(
                    f"{tag}: StateTransitionError raised: {exc}"
                ) from exc
        assert not log_catcher.errors, (
            f"{tag}: illegal state transition logged: {log_catcher.errors}"
        )

        # 4. At most one Live owner, and OPENING/ACTIVE owner holds a current grant or permit.
        rt = probe.live_runtime(session)
        if rt is not None:
            st = rt.status
            if st.state in (LiveWindowState.OPENING, LiveWindowState.ACTIVE):
                assert st.owner_user_id is not None, f"{tag}: {st.state} with no owner"
                valid_holders = set(snap.grants) | set(snap.permits)
                assert st.owner_user_id in valid_holders, (
                    f"{tag}: Live owner {st.owner_user_id} in {st.state} not in holders {valid_holders}"
                )

        # 5. Global detectors subset of consented users (checked when quiescent).
        if quiescent:
            expected_detectors = {(guild.id, uid) for uid in snap.grants}
            actual_detectors = {
                pair for pair in probe.global_detectors() if pair[0] == guild.id
            }
            assert actual_detectors <= expected_detectors, (
                f"{tag}: leaked detectors {actual_detectors - expected_detectors}"
            )
            assert set(snap.permits) <= model_mic, (
                f"{tag}: quiescent permits {set(snap.permits)} > {model_mic}"
            )
            assert set(snap.grants) <= model_ear, (
                f"{tag}: quiescent grants {set(snap.grants)} > {model_ear}"
            )

        # 6. Conversation memory has no entry for a revoked wake user.
        for uid in list(revoked_wake_users):
            if uid not in snap.grants:
                key = memory.key_for(guild.id, user_id=uid, channel_id=7)
                assert key not in memory, (
                    f"{tag}: memory retained for revoked wake user {uid}"
                )

    try:
        for step in range(STEPS):
            op = rng.choice(
                [
                    "consent_add",
                    "consent_remove",
                    "ptt_add",
                    "ptt_remove",
                    "reactions_cleared",
                    "reconcile",
                    "set_provider",
                    "voice_conn_update",
                    "member_voice_update",
                    "wake_detected",
                    "vad_end",
                    "release_gate",
                    "live_pump_and_events",
                    "hangup",
                ]
            )
            uid = rng.choice(USERS)
            member = members[uid]

            if op == "consent_add":
                card_epoch = session.ui_manager.message_epoch
                model_ear.add(uid)
                revoked_wake_users.discard(uid)

                async def _do_consent_add(u: int = uid, ep: int = card_epoch) -> None:
                    if session.ui_manager.message_epoch != ep:
                        return
                    await session.handle_consent_reaction(u, True)

                _spawn(_do_consent_add())

            elif op == "consent_remove":
                card_epoch = session.ui_manager.message_epoch
                old_grant = consent.snapshot.grants.get(uid)
                if old_grant is not None:
                    stale_tokens[uid] = old_grant.token
                    revoked_wake_users.add(uid)
                model_ear.discard(uid)
                inflight_ear_removals[uid] += 1

                async def _do_consent_remove(
                    u: int = uid, ep: int = card_epoch
                ) -> None:
                    try:
                        if session.ui_manager.message_epoch != ep:
                            return
                        await session.handle_consent_reaction(u, False)
                    finally:
                        inflight_ear_removals[u] -= 1

                _spawn(_do_consent_remove())

            elif op == "ptt_add":
                card_epoch = session.ui_manager.message_epoch
                model_mic.add(uid)
                revoked_wake_users.discard(uid)

                async def _do_ptt_add(
                    u: int = uid, m=member, ep: int = card_epoch
                ) -> None:
                    if session.ui_manager.message_epoch != ep:
                        return
                    await session.handle_pushtotalk_reaction(u, True, m)

                _spawn(_do_ptt_add())

            elif op == "ptt_remove":
                card_epoch = session.ui_manager.message_epoch
                model_mic.discard(uid)
                inflight_mic_removals[uid] += 1

                async def _do_ptt_remove(
                    u: int = uid, m=member, ep: int = card_epoch
                ) -> None:
                    try:
                        if session.ui_manager.message_epoch != ep:
                            return
                        await session.handle_pushtotalk_reaction(u, False, m)
                    finally:
                        inflight_mic_removals[u] -= 1

                _spawn(_do_ptt_remove())

            elif op == "reactions_cleared":
                card_epoch = session.ui_manager.message_epoch
                kind = rng.choice([None, "consent", "ptt"])
                cleared_ear = set(model_ear) if kind in (None, "consent") else set()
                cleared_mic = set(model_mic) if kind in (None, "ptt") else set()
                if kind in (None, "consent"):
                    revoked_wake_users.update(consent.snapshot.grants)
                    model_ear.clear()
                    for u in cleared_ear:
                        inflight_ear_removals[u] += 1
                if kind in (None, "ptt"):
                    model_mic.clear()
                    for u in cleared_mic:
                        inflight_mic_removals[u] += 1

                async def _do_clear(
                    k=kind, ce=cleared_ear, cm=cleared_mic, ep: int = card_epoch
                ) -> None:
                    try:
                        if session.ui_manager.message_epoch != ep:
                            return
                        await session.handle_reactions_cleared(k)
                    finally:
                        for u in ce:
                            inflight_ear_removals[u] -= 1
                        for u in cm:
                            inflight_mic_removals[u] -= 1

                _spawn(_do_clear())

            elif op == "reconcile":
                fail = rng.random() < 0.25
                reconcile_fail_next[0] = fail
                ce = set(model_ear) if fail else set()
                cm = set(model_mic) if fail else set()
                if fail:
                    # Uncertain reset revokes all grants & permits locally without changing Discord reactions.
                    revoked_wake_users.update(consent.snapshot.grants)
                    for u in ce:
                        inflight_ear_removals[u] += 1
                    for u in cm:
                        inflight_mic_removals[u] += 1

                async def _do_reconcile(e_set=ce, m_set=cm) -> None:
                    try:
                        await session.reconcile_after_gateway_reset()
                    finally:
                        for u in e_set:
                            inflight_ear_removals[u] -= 1
                        for u in m_set:
                            inflight_mic_removals[u] -= 1

                _spawn(_do_reconcile())

            elif op == "set_provider":
                choices = ["openai", "gemini"] + (
                    ["openai-live"] if mode == "live" else []
                )
                target = rng.choice(choices)
                ctx = SimpleNamespace(send=AsyncMock(), channel=MagicMock())
                _spawn(session.set_provider(ctx, target))

            elif op == "voice_conn_update":
                if rng.random() < 0.5:
                    before_ch, after_ch = SimpleNamespace(id=7), None
                else:
                    before_ch, after_ch = None, SimpleNamespace(id=7)
                _spawn(session.handle_voice_connection_update(before_ch, after_ch))

            elif op == "member_voice_update":
                if uid in present_users and len(present_users) > 1:
                    present_users.discard(uid)
                    _sync_voice_states()
                    _spawn(
                        session.handle_member_voice_update(member, voice_channel, None)
                    )
                else:
                    present_users.add(uid)
                    _sync_voice_states()
                    _spawn(
                        session.handle_member_voice_update(member, None, voice_channel)
                    )

            elif op == "wake_detected":
                grant = consent.snapshot.grants.get(uid)
                if rng.random() < 0.7 and grant is not None:
                    token = grant.token
                else:
                    token = stale_tokens.get(uid, 999999)
                rt = probe.live_runtime(session)
                if rt is not None:
                    rt.on_wake_word_detected(uid, token, user_name=f"User{uid}")
                else:
                    _spawn(session.on_wake_word_detected(member, grant_token=token))

            elif op == "vad_end":
                _spawn(session.on_vad_speech_end(member))

            elif op == "release_gate":
                _release_one_gate()

            elif op == "live_pump_and_events":
                rt = probe.live_runtime(session)
                if rt is not None:
                    clock.advance(rng.uniform(0.1, 2.0))
                    rt.tick()
                    # Emit WindowStartedEvent and TranscriptDeltaEvent for an active Live session, and push a PCM chunk.
                    st = rt.status
                    for p in live_providers:
                        if p.pending:
                            p.resolve_all()
                        if p.sessions and p.calls:
                            last_sess = p.sessions[-1]
                            if (
                                not last_sess.gated
                                and st.state is LiveWindowState.ACTIVE
                            ):
                                try:
                                    p.sink()(
                                        WindowStartedEvent(
                                            window_epoch=last_sess.window_epoch,
                                            socket_epoch=1,
                                            session_id=last_sess.session_id or "",
                                            expires_at_mono=None,
                                            stored=last_sess.stored,
                                            model="gpt-live",
                                        )
                                    )
                                    p.sink()(
                                        TranscriptDeltaEvent(
                                            window_epoch=last_sess.window_epoch,
                                            socket_epoch=1,
                                            role="user",
                                            delta="hello ",
                                            start_ms=0,
                                            end_ms=100,
                                        )
                                    )
                                except Exception:
                                    pass
                    if pumps:
                        pumps[-1].feed(chunk(step))

            elif op == "hangup":
                if probe.live_runtime(session) is not None:
                    ctx = SimpleNamespace(send=AsyncMock(), channel=MagicMock())
                    _spawn(session.hangup_live_window(ctx))

            for _ in range(rng.randint(0, 3)):
                await asyncio.sleep(0)

            _check_invariants(step, quiescent=False)

            # Periodically release gates and settle so long-running invariants are checked too.
            if step % 40 == 39:
                draining[0] = True
                try:
                    _release_all_gates()
                    if active_op_tasks:
                        await asyncio.wait_for(
                            asyncio.gather(
                                *list(active_op_tasks), return_exceptions=True
                            ),
                            timeout=2.0,
                        )
                    _release_all_gates()
                    await asyncio.wait_for(session.wait_quiescent(), timeout=2.0)
                    rt = probe.live_runtime(session)
                    if rt is not None:
                        _release_all_gates()
                        await asyncio.wait_for(rt.wait_idle(), timeout=2.0)
                finally:
                    draining[0] = False
                _check_invariants(step, quiescent=True)

        # Final settle + cleanup.
        draining[0] = True
        _release_all_gates()
        if active_op_tasks:
            await asyncio.wait_for(
                asyncio.gather(*list(active_op_tasks), return_exceptions=True),
                timeout=2.0,
            )
        _release_all_gates()
        rt_before_cleanup = probe.live_runtime(session)
        await asyncio.wait_for(session.cleanup(), timeout=2.0)
        await asyncio.wait_for(session.wait_quiescent(), timeout=2.0)

        # 7. Final post-cleanup invariants.
        tag = f"mode={mode} seed={seed} final"
        assert not probe.pending_tasks(session), (
            f"{tag}: pending tasks {probe.pending_tasks(session)}"
        )
        if rt_before_cleanup is not None:
            assert rt_before_cleanup.closed is True, f"{tag}: Live runtime not closed"
        assert consent.snapshot.grants == {}, f"{tag}: grants remained after cleanup"
        assert consent.snapshot.permits == {}, f"{tag}: permits remained after cleanup"
        assert not any(g == guild.id for g, _ in probe.global_detectors()), (
            f"{tag}: global detectors leaked after cleanup"
        )
        assert not turn_violations, f"{tag}: {turn_violations}"
        for p in live_providers:
            assert not p.violations, f"{tag}: Live push violations {p.violations}"
        for exc in op_exceptions:
            if isinstance(exc, StateTransitionError):
                raise AssertionError(
                    f"{tag}: StateTransitionError raised: {exc}"
                ) from exc
        assert not log_catcher.errors, f"{tag}: {log_catcher.errors}"
    finally:
        root_logger.removeHandler(log_catcher)
        _release_all_gates()
        if not session.is_cleaned_up:
            await session.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["turn", "live"])
async def test_guild_session_seeded_interleaving_invariants(
    mode: str, monkeypatch: pytest.MonkeyPatch
):
    for seed in range(SEEDS):
        await _run_fuzz_seed(seed, mode=mode, monkeypatch=monkeypatch)
