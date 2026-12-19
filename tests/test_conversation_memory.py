"""Phase 3c: ConversationMemory segmentation, bounds, settlement and fork gating."""

from __future__ import annotations

import dataclasses

import pytest

from src.ai_services.events import ContinuityMessage, WindowCloseResult
from src.bot.session.conversation_memory import (
    MAX_CONTINUITY_MESSAGES,
    MAX_CONTINUITY_TOKENS,
    SEGMENT_GAP_S,
    ConversationMemory,
    bound_messages,
    estimate_tokens,
)

GUILD = 10
ALICE = 1
BOB = 2
CHANNEL = 500
FP = "fp-v1"
TTL = 1800.0


def _result(**overrides) -> WindowCloseResult:
    base = dict(
        session_id="sess_1",
        local_reason="idle",
        server_reason="close_requested",
        finalized=True,
        stored=True,
        quarantined=False,
        usage_seconds=12.0,
    )
    base.update(overrides)
    return WindowCloseResult(**base)


def _settle(
    memory: ConversationMemory,
    key,
    result: WindowCloseResult | None = None,
    *,
    token: int = 7,
    epoch: int = 0,
    now: float = 100.0,
    fp: str = FP,
    user_id: int | None = None,
) -> None:
    memory.record_window_closed(
        key,
        result or _result(),
        config_fingerprint=fp,
        grant_token=token,
        disclosure_epoch=epoch,
        now=now,
        user_id=user_id,
    )


def _plan(
    memory: ConversationMemory,
    key,
    *,
    store: bool = True,
    token: int = 7,
    epoch: int = 0,
    now: float = 110.0,
    fp: str = FP,
    ttl: float = TTL,
    user_id: int | None = None,
):
    return memory.build_continuity_plan(
        key,
        store=store,
        config_fingerprint=fp,
        grant_token=token,
        disclosure_epoch=epoch,
        ttl_s=ttl,
        now=now,
        user_id=user_id,
    )


def _say(memory, key, role, text, now):
    memory.record_transcript_delta(key, role, text, now=now)


# --------------------------------------------------------------- segmentation


def test_deltas_within_gap_merge_and_preserve_inner_spaces():
    memory = ConversationMemory("user")
    key = memory.key_for(GUILD, user_id=ALICE)
    _say(memory, key, "user", "Hello", 0.0)
    _say(memory, key, "user", " there,", 0.5)
    _say(memory, key, "user", " ", 1.0)
    _say(memory, key, "user", "friend", 1.0 + SEGMENT_GAP_S)  # Exactly on the boundary.
    memory.flush_transcript(key)
    entry = memory.entry(key)
    assert entry is not None
    assert entry.messages == [ContinuityMessage("user", "Hello there, friend")]


def test_gap_over_threshold_splits_segment():
    memory = ConversationMemory("user")
    key = memory.key_for(GUILD, user_id=ALICE)
    _say(memory, key, "assistant", "First.", 0.0)
    _say(memory, key, "assistant", " Second.", SEGMENT_GAP_S + 0.001)
    memory.flush_transcript(key)
    assert [m.text for m in memory.entry(key).messages] == ["First.", "Second."]


def test_role_change_splits_segment_even_without_gap():
    memory = ConversationMemory("user")
    key = memory.key_for(GUILD, user_id=ALICE)
    _say(memory, key, "user", "What time is it?", 0.0)
    _say(memory, key, "assistant", "It is noon.", 0.1)
    _say(memory, key, "user", "Thanks", 0.2)
    memory.flush_transcript(key)
    assert memory.entry(key).messages == [
        ContinuityMessage("user", "What time is it?"),
        ContinuityMessage("assistant", "It is noon."),
        ContinuityMessage("user", "Thanks"),
    ]


def test_whitespace_only_delta_never_starts_a_segment():
    memory = ConversationMemory("user")
    key = memory.key_for(GUILD, user_id=ALICE)
    _say(memory, key, "user", "   ", 0.0)
    _say(memory, key, "user", "", 0.1)
    assert key not in memory
    _say(memory, key, "user", "hi", 0.2)
    _say(memory, key, "assistant", "  \n", 0.3)  # Would start a new segment: ignored.
    _say(memory, key, "user", " again", 0.4)  # Still the open user segment.
    memory.flush_transcript(key)
    assert memory.entry(key).messages == [ContinuityMessage("user", "hi again")]


def test_settlement_flushes_open_segment():
    memory = ConversationMemory("user")
    key = memory.key_for(GUILD, user_id=ALICE)
    _say(memory, key, "assistant", "Partial reply", 0.0)
    _settle(memory, key)
    entry = memory.entry(key)
    assert entry.open_segment is None
    assert entry.messages == [ContinuityMessage("assistant", "Partial reply")]


# --------------------------------------------------------------------- bounds


def test_estimate_tokens_is_conservative_for_cjk():
    assert estimate_tokens("") == 1
    assert estimate_tokens("abc") == 1
    assert estimate_tokens("abcd") == 2
    assert estimate_tokens("你好世界") == 4  # 12 UTF-8 bytes: one token per char.


def test_message_cap_drops_oldest_first():
    memory = ConversationMemory("user")
    key = memory.key_for(GUILD, user_id=ALICE)
    t = 0.0
    for i in range(MAX_CONTINUITY_MESSAGES + 40):
        role = "user" if i % 2 == 0 else "assistant"
        _say(memory, key, role, f"m{i}", t)
        t += 0.01
    _settle(memory, key)
    messages = memory.entry(key).messages
    assert len(messages) == MAX_CONTINUITY_MESSAGES
    assert messages[0].text == "m40"
    assert messages[-1].text == f"m{MAX_CONTINUITY_MESSAGES + 39}"


@pytest.mark.parametrize("unit", ["word ", "語"])
def test_token_cap_holds_for_ascii_and_cjk(unit):
    memory = ConversationMemory("user")
    key = memory.key_for(GUILD, user_id=ALICE)
    t = 0.0
    for i in range(60):
        role = "user" if i % 2 == 0 else "assistant"
        _say(memory, key, role, f"{i}:" + unit * 300, t)
        t += 0.01
    _settle(memory, key)
    messages = memory.entry(key).messages
    total = sum(estimate_tokens(m.text) for m in messages)
    assert total <= MAX_CONTINUITY_TOKENS
    assert messages[-1].text.startswith("59:")  # Newest survives.
    assert not any(m.text.startswith("0:") for m in messages)  # Oldest dropped.


def test_single_oversized_newest_message_is_tail_truncated():
    huge = "前" * 5000 + "END"  # About 5001 estimated tokens by itself.
    giant = "x" * 30000 + "TAIL"  # About 10002 estimated tokens: over the cap alone.
    kept = bound_messages(
        [ContinuityMessage("user", huge), ContinuityMessage("assistant", giant)]
    )
    assert len(kept) == 1
    assert kept[0].role == "assistant"
    assert kept[0].text.endswith("TAIL")
    assert estimate_tokens(kept[0].text) <= MAX_CONTINUITY_TOKENS


def test_open_segment_growth_is_bounded():
    memory = ConversationMemory("user")
    key = memory.key_for(GUILD, user_id=ALICE)
    for i in range(4000):
        _say(memory, key, "assistant", "漢字漢字漢字", i * 0.001)
    _settle(memory, key)
    messages = memory.entry(key).messages
    assert sum(estimate_tokens(m.text) for m in messages) <= MAX_CONTINUITY_TOKENS


# ------------------------------------------------------------ fork eligibility


def _forkable_memory() -> tuple[ConversationMemory, tuple[int, int]]:
    memory = ConversationMemory("user")
    key = memory.key_for(GUILD, user_id=ALICE)
    _say(memory, key, "user", "remember the blue key", 50.0)
    _say(memory, key, "assistant", "Noted.", 51.0)
    _settle(memory, key)
    return memory, key


def test_fork_when_every_condition_holds_with_input_fallback():
    memory, key = _forkable_memory()
    plan = _plan(memory, key)
    assert plan.mode == "fork"
    assert plan.fork_session_id == "sess_1"
    assert plan.store is True
    assert plan.config_fingerprint == FP
    assert plan.initial_input == (
        ContinuityMessage("user", "remember the blue key"),
        ContinuityMessage("assistant", "Noted."),
    )


def test_expired_server_reason_is_forkable():
    memory = ConversationMemory("user")
    key = memory.key_for(GUILD, user_id=ALICE)
    _settle(memory, key, _result(server_reason="expired"))
    assert _plan(memory, key).mode == "fork"


@pytest.mark.parametrize(
    "result_overrides, expected",
    [
        ({"stored": False}, "input"),
        ({"finalized": False}, "input"),
        ({"server_reason": "error"}, "input"),
        ({"server_reason": None}, "input"),
        ({"session_id": None}, "input"),
        ({"quarantined": True}, "fresh"),
        ({"server_reason": "content"}, "fresh"),
        ({"local_reason": "content"}, "fresh"),
        ({"local_reason": "consent_revoked"}, "fresh"),
    ],
)
def test_settlement_violations_never_fork(result_overrides, expected):
    memory = ConversationMemory("user")
    key = memory.key_for(GUILD, user_id=ALICE)
    _say(memory, key, "user", "hello", 50.0)
    _settle(memory, key, _result(**result_overrides))
    plan = _plan(memory, key)
    assert plan.mode == expected
    assert plan.fork_session_id is None


def test_plan_side_violations_never_fork():
    # store=False on the next window: input only.
    memory, key = _forkable_memory()
    assert _plan(memory, key, store=False).mode == "input"
    # Fingerprint mismatch: input only, and the entry survives.
    assert _plan(memory, key, fp="fp-v2").mode == "input"
    assert _plan(memory, key).mode == "fork"
    # TTL exceeded: fresh and evicted.
    memory, key = _forkable_memory()
    assert _plan(memory, key, now=100.0 + TTL + 0.01).mode == "fresh"
    assert key not in memory
    # Grant token changed (revoke and re-grant): fresh and evicted.
    memory, key = _forkable_memory()
    assert _plan(memory, key, token=8).mode == "fresh"
    assert key not in memory
    assert _plan(memory, key, token=7).mode == "fresh"
    # Disclosure epoch advanced: fresh and evicted.
    memory, key = _forkable_memory()
    assert _plan(memory, key, epoch=1).mode == "fresh"
    assert key not in memory


def test_ttl_boundary_is_inclusive():
    memory, key = _forkable_memory()
    assert _plan(memory, key, now=100.0 + TTL).mode == "fork"


def test_empty_history_with_unforkable_close_is_fresh():
    memory = ConversationMemory("user")
    key = memory.key_for(GUILD, user_id=ALICE)
    _settle(memory, key, _result(stored=False))
    plan = _plan(memory, key)
    assert plan.mode == "fresh"
    assert plan.store is True


def test_unsettled_entry_is_never_replayed():
    memory = ConversationMemory("user")
    key = memory.key_for(GUILD, user_id=ALICE)
    _say(memory, key, "user", "in flight", 0.0)
    assert _plan(memory, key, now=1.0).mode == "fresh"
    assert key not in memory


def test_no_entry_is_fresh():
    memory = ConversationMemory("user")
    plan = _plan(memory, memory.key_for(GUILD, user_id=ALICE), store=False)
    assert plan == dataclasses.replace(
        plan, mode="fresh", initial_input=(), store=False
    )


# --------------------------------------------------------------- invalidation


@pytest.mark.parametrize(
    "overrides",
    [
        {"quarantined": True},
        {"local_reason": "consent_revoked"},
        {"server_reason": "content"},
        {"local_reason": "content"},
    ],
)
def test_wiping_settlement_erases_prior_forkable_history(overrides):
    memory, key = _forkable_memory()
    _say(memory, key, "user", "secret", 105.0)
    _settle(memory, key, _result(session_id="sess_2", **overrides), now=106.0)
    assert key not in memory
    assert memory.entry(key) is None
    assert _plan(memory, key, now=107.0).mode == "fresh"


def test_clear_user_wipes_session_id_and_messages():
    memory, key = _forkable_memory()
    bob_key = memory.key_for(GUILD, user_id=BOB)
    _settle(memory, bob_key, token=9)
    memory.clear_user(GUILD, ALICE)
    assert key not in memory
    assert bob_key in memory
    assert _plan(memory, key).mode == "fresh"


def test_invalidate_session_id_keeps_messages():
    memory, key = _forkable_memory()
    memory.invalidate_session_id(key)
    plan = _plan(memory, key)
    assert plan.mode == "input"
    assert len(plan.initial_input) == 2
    memory.invalidate_session_id(key, wipe=True)
    assert key not in memory


def test_voice_reconnect_preserves_but_channel_move_and_disconnect_clear():
    memory, key = _forkable_memory()
    other_guild_key = memory.key_for(GUILD + 1, user_id=ALICE)
    _settle(memory, other_guild_key)
    # A -> None -> A: the runtime does not call clear_guild.
    assert _plan(memory, key).mode == "fork"
    # A -> B, or /disconnect: clear_guild wipes only this guild.
    memory.clear_guild(GUILD)
    assert key not in memory
    assert other_guild_key in memory
    assert _plan(memory, key).mode == "fresh"


def test_evict_expired():
    memory, key = _forkable_memory()
    assert memory.evict_expired(now=100.0 + TTL, ttl_s=TTL) == 0
    assert memory.evict_expired(now=100.0 + TTL + 1, ttl_s=TTL) == 1
    assert len(memory) == 0


# ---------------------------------------------------------------------- scope


def test_user_scope_isolates_alice_and_bob():
    memory = ConversationMemory("user")
    alice = memory.key_for(GUILD, user_id=ALICE, channel_id=CHANNEL)
    bob = memory.key_for(GUILD, user_id=BOB, channel_id=CHANNEL)
    assert alice != bob
    _say(memory, alice, "user", "alice private", 0.0)
    _settle(memory, alice, token=7)
    plan = _plan(memory, bob, token=9)
    assert plan.mode == "fresh"
    assert plan.initial_input == ()


def test_channel_scope_shares_within_channel_but_honours_revocation():
    memory = ConversationMemory("channel")
    alice = memory.key_for(GUILD, user_id=ALICE, channel_id=CHANNEL)
    bob = memory.key_for(GUILD, user_id=BOB, channel_id=CHANNEL)
    assert alice == bob == (GUILD, CHANNEL)
    _say(memory, alice, "user", "team plan", 0.0)
    _settle(memory, alice, token=7, user_id=ALICE)
    shared = _plan(memory, bob, token=9, user_id=BOB, store=False)
    assert shared.mode == "input"
    assert shared.initial_input == (ContinuityMessage("user", "team plan"),)
    # Alice revoked and re-granted: her new token must not reuse the history.
    assert _plan(memory, alice, token=8, user_id=ALICE).mode == "fresh"
    assert alice not in memory


def test_channel_scope_clear_user_wipes_shared_entries_she_touched():
    memory = ConversationMemory("channel")
    key = memory.key_for(GUILD, user_id=ALICE, channel_id=CHANNEL)
    other = memory.key_for(GUILD, user_id=BOB, channel_id=CHANNEL + 1)
    _settle(memory, key, token=7, user_id=ALICE)
    _settle(memory, other, token=9, user_id=BOB)
    memory.clear_user(GUILD, ALICE)
    assert key not in memory
    assert other in memory


def test_channel_scope_requires_identifiers():
    memory = ConversationMemory("channel")
    with pytest.raises(ValueError):
        memory.key_for(GUILD, user_id=ALICE)
    with pytest.raises(ValueError):
        _settle(memory, (GUILD, CHANNEL))
    with pytest.raises(ValueError):
        ConversationMemory("guild")  # type: ignore[arg-type]


def test_default_scope_follows_config(monkeypatch):
    from src.config.config import Config

    monkeypatch.setattr(Config, "LIVE_CONTEXT_SCOPE", "channel")
    assert ConversationMemory().scope == "channel"
    monkeypatch.setattr(Config, "LIVE_CONTEXT_SCOPE", "user")
    assert ConversationMemory().scope == "user"


def test_b1_clear_user_returns_removed_keys_and_nb3_caps_initial_cjk_delta():
    memory = ConversationMemory("channel")
    key = memory.key_for(GUILD, user_id=ALICE, channel_id=CHANNEL)
    _say(memory, key, "user", "你" * 50_000, 1.0)
    entry = memory.entry(key)
    assert entry is not None and entry.open_segment is not None
    # NB3: oversized initial delta is capped immediately, not left unbounded until flush.
    assert entry.open_segment.size <= 30_000
    _settle(memory, key, token=7, user_id=ALICE)
    removed = memory.clear_user(GUILD, ALICE)
    assert removed == {key}
    assert memory.clear_user(GUILD, ALICE) == set()
