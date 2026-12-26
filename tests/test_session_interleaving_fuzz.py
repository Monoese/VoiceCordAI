"""Seeded interleaving fuzz for ``GuildSession`` (one person at a time).

The call that everybody shares has its own in `test_shared_session_fuzz.py`.

Drives real ``BotState`` + ``StateTransitionValidator``, ``ConsentRegistry``,
``ConversationMemory`` and ``LiveWindowRuntime`` with fake network/audio edges and event-gated async operations released in random order.

A deterministic prefix exercises the same operation handlers as the random
schedule so every seed tests real transitions and the push oracle.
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

from src.ai_services.events import (
    ReplyFinishedEvent,
    TranscriptDeltaEvent,
    WindowOwner,
    WindowStartedEvent,
    ToolBatchRequestedEvent,
    ToolOutput,
)
from tests.ai_services.fake_live_server import FakeLiveWSServer
from tests.support.live_windows import Window
from src.bot.session.guild_session import GuildSession
from src.bot.session.live_policy import LiveWindowState
from src.bot.state import BotStateEnum
from src.config.config import Config
from src.core.consent import ConsentGrant, ConsentRegistry
from tests.support import probe
from tests.support.fake_runner import TaskHarness, ClientProvider
from src.ai_services.registry import PROVIDERS
from src.core.tasks import TaskResult
from tests.support.live_harness import (
    LIVE_CAPS,
    MANUAL_CAPS,
    FakeClock,
    FakeProvider,
    FakeSession,
    chunk,
)
from tests.support.providers import spec, specs

SEEDS = int(os.environ.get("VCAI_FUZZ_SEEDS", "8"))
START = int(os.environ.get("VCAI_FUZZ_START", "0"))  # To split a deep run.
STEPS = 200
USERS = (1, 2, 3)
CLOSING = (LiveWindowState.CLOSING, LiveWindowState.QUARANTINE_CLOSE)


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
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = random.Random(seed)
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
    coverage: Counter[str] = Counter()
    op_exceptions: list[BaseException] = []
    live_providers: list[FakeProvider] = []

    # Shared model of Discord voice channel & status card reactions.
    present_users: set[int] = set(USERS)
    voice_channel = SimpleNamespace(id=7, voice_states={uid: None for uid in USERS})
    model_ear: set[int] = set()
    model_mic: set[int] = set()
    known_words: dict[str, frozenset[int]] = {}  # Every line, and who said it.
    forgotten_words: set[str] = set()
    leaks: list[str] = []
    stale_tokens: dict[int, int] = {}

    def _on_revoke(grant: ConsentGrant) -> None:
        if grant.source == "wake_word":
            stale_tokens[grant.user_id] = grant.token

    # Users whose remove/clear is in flight (ref-counted so overlapping ops don't clobber).
    inflight_ear_removals: Counter[int] = Counter()
    inflight_mic_removals: Counter[int] = Counter()
    reconcile_fail_next = [False]

    def _sync_voice_states() -> None:
        voice_channel.voice_states = {uid: None for uid in present_users}

    class _TrackedLiveProvider(FakeProvider):
        async def open_window(self, **kwargs):
            opened = await super().open_window(**kwargs)
            if not kwargs["cancel_signal"].cancelled:
                agreed = consent.snapshot.agreed
                for message in kwargs["continuity"].initial_input:
                    for word in message.text.split():
                        if word in forgotten_words or not known_words[word] <= agreed:
                            leaks.append(word)
                    coverage["told"] += 1
            return opened

    def _factory(caps):
        def make(**_):
            p = _TrackedLiveProvider(consent)
            p.capabilities = caps
            live_providers.append(p)
            return p

        return make

    manual, live = _factory(MANUAL_CAPS), _factory(LIVE_CAPS)
    session = GuildSession(
        guild,
        bot,
        specs(
            spec("openai", factory=manual),
            spec("gemini", factory=manual),
            spec("openai-live", factory=live),
            spec("gemini-live", factory=live),
        ),
    )
    consent = probe.consent(session)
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

    async def _rebuild(*_args):
        session.ui_manager.standby_message = status_msg
        return True

    session.ui_manager.finish_disclosure_rebuild = _rebuild
    session.ui_manager.restore_reactions = AsyncMock()
    orig_detach = session.ui_manager.detach_for_disclosure

    def _tracked_detach(new_version: str):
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

    async def _gated_preflight(_preferences):
        if not draining[0]:
            gate = asyncio.Event()
            gates.append(gate)
            await gate.wait()

    session.ai_coordinator.preflight = _gated_preflight

    first, second = "openai", "gemini"  # `/set` also visits the shared calls.
    await state.set_state(BotStateEnum.STANDBY)
    session.origin_channel_id = voice_channel.id
    provider = manual()
    session.ai_coordinator.active_ai_service_manager = provider
    await state.set_active_ai_provider_name(first)
    assert await session.live.start_live_mode(provider)

    log_catcher = _StateTransitionLogCatcher()
    root_logger = logging.getLogger("src.bot")
    root_logger.addHandler(log_catcher)

    active_op_tasks: set[asyncio.Task] = set()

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
        tag = f"seed={seed} step={step}"
        if op_exceptions:
            raise AssertionError(
                f"{tag}: unexpected operation error"
            ) from op_exceptions[0]
        # 1. No unconsented pushes and no question asked without a permit.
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
        # A released press keeps its permit until its call has settled.
        answering = {u for u in snap.permits if session.live.answers(u)}
        closing = probe.live_runtime(session)
        if closing is not None and closing.state in CLOSING:
            answering.add(closing.status.owner_user_id)
        assert set(snap.permits) <= (model_mic | inflight_mic | answering), (
            f"{tag}: permits={set(snap.permits)} not <= model_mic={model_mic} | {inflight_mic}"
        )
        assert set(snap.grants) <= (model_ear | inflight_ear), (
            f"{tag}: grants={set(snap.grants)} not <= model_ear={model_ear} | {inflight_ear}"
        )

        # 3. Every BotState transition was legal.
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
            assert set(snap.permits) <= model_mic | answering, (
                f"{tag}: quiescent permits {set(snap.permits)} > {model_mic}"
            )
            assert set(snap.grants) <= model_ear, (
                f"{tag}: quiescent grants {set(snap.grants)} > {model_ear}"
            )

        # 6. A vendor is told only what its speakers agreed to, and nothing forgotten.
        assert not leaks, f"{tag}: told without consent: {leaks}"

    consent.subscribe(_on_revoke)
    try:
        prefix = (
            "consent_add",
            "member_voice_update",
            "member_voice_update",
            "wake_detected",
            "live_pump_and_events",
            "voice_conn_update",
            "voice_conn_update",
            "set_provider",
        )
        for step in range(-len(prefix), STEPS):
            scripted = step < 0
            op = (
                prefix[step]
                if scripted
                else rng.choice(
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
                        "utterance_end",
                        "reply_finished",
                        "release_gate",
                        "live_pump_and_events",
                        "hangup",
                        "forget",
                    ]
                )
            )
            uid = USERS[0] if scripted else rng.choice(USERS)
            member = members[uid]

            if op == "consent_add":
                card_epoch = session.ui_manager.message_epoch
                model_ear.add(uid)

                async def _do_consent_add(u: int = uid, ep: int = card_epoch) -> None:
                    if session.ui_manager.message_epoch != ep:
                        return
                    await session.handle_consent_reaction(u, True)

                _spawn(_do_consent_add())

            elif op == "consent_remove":
                card_epoch = session.ui_manager.message_epoch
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
                target = (
                    second
                    if scripted
                    else rng.choice(["openai", "gemini", "openai-live", "gemini-live"])
                )
                ctx = SimpleNamespace(send=AsyncMock(), channel=MagicMock())
                _spawn(session.set_provider(ctx, target))

            elif op == "voice_conn_update":
                before_ch, after_ch = (7, None) if session.voice_ok else (None, 7)
                _spawn(session.handle_voice_connection_update(before_ch, after_ch))

            elif op == "member_voice_update":
                leaving = uid in present_users and len(present_users) > 1
                if leaving:
                    present_users.discard(uid)
                else:
                    present_users.add(uid)
                _sync_voice_states()
                before = SimpleNamespace(channel=voice_channel if leaving else None)
                after = SimpleNamespace(channel=None if leaving else voice_channel)
                _spawn(session.handle_member_voice_update(member, before, after))

            elif op == "wake_detected":
                grant = consent.snapshot.grants.get(uid)
                if (scripted or rng.random() < 0.7) and grant is not None:
                    token = grant.token
                else:
                    token = stale_tokens.get(uid, 999999)
                rt = probe.live_runtime(session)
                if rt is not None:
                    rt.on_wake_word_detected(uid, token, user_name=f"User{uid}")

            elif op == "utterance_end":
                if pumps and pumps[-1].finished:
                    pumps[-1].end(speech=rng.random() < 0.8)

            elif op == "reply_finished":
                for p in live_providers:
                    if p.sessions and p.sessions[-1].ended_after is not None:
                        p.sink()(ReplyFinishedEvent(p.sessions[-1].window_epoch, 1))
                        coverage["answered"] += 1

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
                                word = f"w{len(known_words)}"
                                known_words[word] = frozenset({last_sess.owner.user_id})
                                p.sink()(
                                    TranscriptDeltaEvent(
                                        window_epoch=last_sess.window_epoch,
                                        socket_epoch=1,
                                        role="user",
                                        delta=f"{word} ",
                                        start_ms=0,
                                        end_ms=100,
                                    )
                                )
                    if pumps:
                        pumps[-1].feed(chunk(step))

            elif op == "hangup":
                if probe.live_runtime(session) is not None:
                    ctx = SimpleNamespace(
                        send=AsyncMock(), defer=AsyncMock(), channel=MagicMock()
                    )
                    _spawn(session.live.hangup_live_window(ctx))

            elif op == "forget":

                async def _do_forget() -> None:
                    forgotten_words.update(known_words)
                    await session.live.clear_history(MagicMock(send=AsyncMock()))

                _spawn(_do_forget())

            if scripted:
                draining[0] = True
                await asyncio.gather(*active_op_tasks)
                _release_all_gates()
                await session.wait_quiescent()
                draining[0] = False
                if op == "member_voice_update":
                    assert (uid in probe.resident_detectors(session)) == (
                        uid in present_users
                    )
                    coverage["member_leave" if leaving else "member_join"] += 1
                elif op == "wake_detected":
                    rt = probe.live_runtime(session)
                    for _ in range(50):
                        if rt.state is LiveWindowState.ACTIVE:
                            break
                        _release_all_gates()
                        await asyncio.sleep(0)
                    assert rt.state is LiveWindowState.ACTIVE, seed
                    coverage["wake_call"] += 1
                elif op == "live_pump_and_events":
                    call = provider.sessions[-1]
                    for _ in range(50):
                        if call.pushes:
                            break
                        await asyncio.sleep(0)
                    assert call.pushes, seed
                    coverage["wake_push"] += 1
                elif op == "voice_conn_update":
                    assert session.voice_ok == (after_ch is not None)
                    coverage["reconnect" if session.voice_ok else "disconnect"] += 1
                elif op == "set_provider" and state.active_ai_provider_name == target:
                    assert session.live.runtime.provider is live_providers[-1]
                    coverage["switch"] += 1
            else:
                for _ in range(rng.randint(0, 3)):
                    await asyncio.sleep(0)

            _check_invariants(step, quiescent=False)

            # Periodically release gates and settle so long-running invariants are checked too.
            if step == -1:
                required = {
                    "member_leave",
                    "member_join",
                    "wake_call",
                    "wake_push",
                    "disconnect",
                    "reconnect",
                    "switch",
                }
                assert not required.difference(coverage), (seed, coverage)
            if step >= 0 and step % 40 == 39:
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
        tag = f"seed={seed} final"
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
        if op_exceptions:
            raise AssertionError(
                f"{tag}: unexpected operation error"
            ) from op_exceptions[0]
        for p in live_providers:
            assert not p.violations, f"{tag}: Live push violations {p.violations}"
        assert not log_catcher.errors, f"{tag}: {log_catcher.errors}"
    finally:
        consent.unsubscribe(_on_revoke)
        root_logger.removeHandler(log_catcher)
        draining[0] = True
        _release_all_gates()
        if active_op_tasks:
            await asyncio.gather(*active_op_tasks, return_exceptions=True)
        if not session.is_cleaned_up:
            await session.cleanup()


async def _task_seed(seed):
    """Use an independent RNG so adding task schedules never drops audio coverage."""
    rng = random.Random(seed)
    h = TaskHarness(provider=ClientProvider(None))
    h.provider.consent = h.consent
    h.session.ai_coordinator.provider_specs = PROVIDERS
    rt = h.rt
    frozen = {}
    silenced = {}
    by_result = {}

    def configure(handle):
        # Capture at the synchronous abort boundary, before callbacks run.
        card = next(c for c in h.cards if c.kwargs["view"].job_id == handle.job_id)

        def record_abort():
            # A failed amendment stops only the runner; the gateway owes an
            # honest notice that it may have run. A later hard revoke still fences that notice.
            if handle.abort != "runner_lost":
                frozen.setdefault(handle.job_id, card.edit.call_count)

        handle.on_abort = record_abort

    h.runner.configure = configure
    operations = [
        "task_delegate",
        "task_amend",
        "task_progress",
        "task_finish",
        "task_cancel_cmd",
        "task_card_button",
        "mode_switch",
        "let_go",
        "release",
        "revoke",
        "tick",
        "leave",
        "open",
        "hangup",
    ]
    prefixes = [
        ["task_delegate", "task_amend", "task_amend", "task_progress", "task_finish"],
        ["task_delegate", "handoff", "task_finish"],
        ["task_delegate", "release", "revoke", "open", "task_finish"],
        ["task_delegate", "release", "leave", "open", "task_finish"],
        ["hold_write", "task_delegate", "task_cancel_cmd", "resume_write"],
        ["task_delegate", "mode_switch", "task_card_button"],
        ["task_delegate", "expire", "task_finish"],
        ["race_spawn", "task_cancel_cmd", "resume_spawn"],
        ["task_delegate", "hold_close", "task_finish", "resume_close"],
    ]

    async def spin(n):
        for _ in range(n):
            await asyncio.sleep(0)

    def check(step):
        tag = seed, step
        assert len(h.gateway.jobs) <= Config.PI_MAX_JOBS_PER_GUILD, tag
        assert len({job.principal.user_id for job in h.gateway.jobs.values()}) == len(
            h.gateway.jobs
        )
        for session in h.provider.sessions:
            assert not session.after_gate, tag
            if session in silenced:
                assert len(session.spoken) == silenced[session], tag
            for text in session.spoken:
                if text in by_result:
                    req = by_result[text]
                    assert (
                        req.window_epoch == session.window_epoch
                        and req.principal.user_id == session.owner.user_id
                    ), tag
        for job in h.runner.jobs:
            if job.abort:
                card = next(c for c in h.cards if c.kwargs["view"].job_id == job.job_id)
                if job.abort == "runner_lost":
                    assert all(
                        "may have run" in call.kwargs["content"]
                        for call in card.edit.call_args_list
                    ), tag
                else:
                    assert card.edit.call_count == frozen[job.job_id], tag
                assert all(job.job_id not in s.spoken for s in h.provider.sessions), tag
        assert (
            all(
                h.clock() - d.started_at < 120
                for d in rt.policy.pending_delegations.values()
            )
            or rt.state is not LiveWindowState.ACTIVE
        ), tag

    try:
        prefix = ["open", *prefixes[seed % len(prefixes)]]
        for step, op in enumerate(prefix + rng.choices(operations, k=36)):
            scripted = step < len(prefix)
            window = rt.session if rt.state is LiveWindowState.ACTIVE else None
            job = h.runner.jobs[-1] if h.runner.jobs else None
            uid = job.request.principal.user_id if job else 42
            if op == "open" and rt.state is LiveWindowState.STANDBY:
                if scripted or rng.random() < 0.5:
                    h.consent.issue_ptt_permit(42)
                    rt.on_ptt_added(42)
                else:
                    rt.on_wake_word_detected(42, h.consent.grant(42).token)
            elif op in {"task_delegate", "task_amend", "race_spawn"} and window:
                if op == "race_spawn":

                    def hold_spawn(handle):
                        configure(handle)
                        handle.start.clear()

                    h.runner.configure = hold_spawn
                window.delegate(
                    "Also 北京" if step % 2 else "Actually 上海",
                    late=scripted or rng.choice([True, False]),
                )
                if op == "race_spawn":
                    await spin(10)
                    assert h.runner.jobs and h.runner.jobs[-1].spawned.is_set()
                    assert not h.runner.jobs[-1].streaming
                    h.runner.configure = configure
            elif op == "resume_spawn":
                assert job.abort and not job.streaming
                job.start.set()
            elif op == "hold_close":
                job.close_allowed.clear()
            elif op == "resume_close":
                assert job.closing.is_set() and not job.closed
                job.close_allowed.set()
            elif op == "task_progress" and job:
                job.progress()
            elif op == "task_finish" and job:
                by_result[job.job_id] = job.request
                job.result = TaskResult(
                    job.job_id, "completed", job.job_id, job.job_id, 0
                )
                job.finish()
            elif op == "task_cancel_cmd":
                h.session.live.cancel_task(uid)
            elif op == "task_card_button" and h.cards:
                card = h.cards[-1] if scripted else rng.choice(h.cards)
                interaction = SimpleNamespace(
                    user=h.member,
                    guild_id=h.session.guild.id,
                    channel_id=h.channel.id,
                    message=card,
                    response=AsyncMock(),
                )
                await card.kwargs["view"].cancel.callback(interaction)
            elif op == "mode_switch" and h.gateway.jobs:
                ctx = SimpleNamespace(send=AsyncMock())
                await h.session.switcher.set_brain(ctx, "cloud")
                assert "background tasks" in ctx.send.await_args.args[0]
            elif op == "let_go" and window:
                rt.on_ptt_released(window.owner.user_id)
            elif op == "release" and window:
                before = job.abort if job else None
                rt.on_ptt_removed(window.owner.user_id)
                h.consent.revoke_ptt_permit_sync(window.owner.user_id)
                assert not job or before == job.abort
            elif op in {"revoke", "leave"}:
                active = job and job.streaming
                if window and window.owner.user_id == uid:
                    silenced.setdefault(window, len(window.spoken))
                if op == "revoke":
                    await h.session.handle_consent_reaction(uid, False)
                else:
                    h.session.live.on_member_left(uid)
                assert not active or job.abort
            elif op == "handoff":
                assert rt.on_ptt_released(42)  # Now it only waits for the task.
                h.clock.advance(8)
                h.consent.issue_ptt_permit(43)
                assert rt.on_ptt_added(43) == "handoff"
            elif op == "hangup":
                rt.hangup()
            elif op in {"tick", "expire"}:
                h.clock.advance(120 if scripted else rng.uniform(0, 45))
                rt.tick()
            elif op == "hold_write":
                h.sent.clear()
            elif op == "resume_write":
                h.sent.set()
            if op != "race_spawn":
                await spin(10 if scripted else rng.randrange(4))
            if scripted and op == "task_delegate" and h.sent.is_set():
                assert h.runner.jobs and h.runner.jobs[-1].streaming
            if scripted and op == "task_amend":
                assert job.amendments[-1].action == (
                    "follow_up" if step % 2 else "steer"
                )
            check(step)
    finally:
        for handle in h.runner.jobs:
            handle.close_allowed.set()
        await h.close()
    check("teardown")
    assert h.runner.closed and not h.gateway.jobs and not h.session.deps.tasks.control
    assert all(c.kwargs["view"].is_finished() for c in h.cards)
    assert all(
        c.delete.await_count == 1 for c in h.cards if c.kwargs["view"].job_id in frozen
    )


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


@pytest.mark.asyncio
async def test_seeded_task_interleavings():
    for seed in range(START, START + SEEDS):
        await _task_seed(seed)


def test_push_oracle_reports_audio_without_a_grant():
    consent = ConsentRegistry()
    provider = FakeProvider(consent)
    grant = consent.grant(1)
    owner = WindowOwner(
        1, 1, "Ada", "wake_word", grant.token, grant.disclosure_epoch, "live.v1"
    )
    session = FakeSession(
        provider, window_epoch=1, session_id="s", owner=owner, stored=False
    )
    assert session.push(b"") and not provider.violations
    consent.revoke_sync(1)
    session.push(b"")
    assert provider.violations


@pytest.mark.asyncio
async def test_guild_session_seeded_interleaving_invariants(
    monkeypatch: pytest.MonkeyPatch,
):
    for seed in range(START, START + SEEDS):
        with monkeypatch.context() as patch:
            await _run_fuzz_seed(seed, monkeypatch=patch)
