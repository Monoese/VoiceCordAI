"""Guild-scoped local continuity storage and fork eligibility for Live windows.

The Live API streams transcripts as deltas and never sends a
``transcript.done`` event, so this module segments deltas into whole
messages with a 1,200 ms gap rule. It keeps a bounded, text-only history per
scope key that can be replayed through ``SessionConfigParam.input``. It also
decides whether a new window may *fork* the previous stored server session or
must fall back to ``input`` / ``fresh`` mode.

Privacy rules enforced here:

* A quarantined, consent-revoked or content-rejected window wipes the whole
  entry, both ``last_session_id`` and local messages, so that history can never
  leak into a later window.
* A window is only forkable when it was stored, finalized by the server, and
  closed for a benign server reason (``close_requested`` / ``expired``).
* A changed grant token (revoke and re-grant), a changed disclosure epoch, or
  an expired TTL always breaks continuity.

Every public method is synchronous with zero awaits. The consent revocation
fence calls ``clear_user`` / ``clear_guild`` from inside the registry's revoke
callback, which may run off the event loop, so an internal lock guards the
dictionary. The lock is never held across I/O.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field, replace
from typing import Literal

from src.ai_services.events import ContinuityMessage, ContinuityPlan, WindowCloseResult
from src.config.config import Config

MAX_CONTINUITY_MESSAGES = 128
"""Hard cap on replayed messages, comfortably under ``SessionConfigParam.input`` limits."""

MAX_CONTINUITY_TOKENS = 8192
"""Hard cap on estimated replay tokens (see `estimate_tokens`)."""

SEGMENT_GAP_S = 1.2
"""A same-role delta later than this starts a new message (no ``transcript.done`` exists)."""

FORKABLE_SERVER_REASONS = frozenset({"close_requested", "expired"})
"""Server close reasons after which a stored session may be forked."""

type ContextScope = Literal["user", "channel"]
type ScopeKey = tuple[int, int]
type TranscriptRole = Literal["user", "assistant"]

# One estimated token per 3 UTF-8 bytes. ASCII runs ~4 chars/token, so this
# over-counts English. CJK is 3 bytes/char, i.e. one token per character, which
# matches or exceeds modern tokenizers. Either way the cap is conservative.
_BYTES_PER_TOKEN = 3
_MAX_SEGMENT_BYTES = MAX_CONTINUITY_TOKENS * _BYTES_PER_TOKEN


def estimate_tokens(text: str) -> int:
    """Conservative token estimate: ceil(utf8_bytes / 3), at least 1."""
    return max(1, -(-len(text.encode("utf-8")) // _BYTES_PER_TOKEN))


def _keep_tail_within(text: str, max_tokens: int) -> str:
    """Keep the newest suffix of `text` whose estimate fits `max_tokens`."""
    if max_tokens <= 0:
        return ""
    budget = max_tokens * _BYTES_PER_TOKEN
    used = 0
    start = len(text)
    while start > 0:
        size = len(text[start - 1].encode("utf-8"))
        if used + size > budget:
            break
        used += size
        start -= 1
    return text[start:].lstrip()


def bound_messages(
    messages: list[ContinuityMessage],
    *,
    max_messages: int = MAX_CONTINUITY_MESSAGES,
    max_tokens: int = MAX_CONTINUITY_TOKENS,
) -> list[ContinuityMessage]:
    """Drop the oldest messages until both caps hold.

    If the newest message alone exceeds the token cap, it is truncated to its
    newest tail, the most recent speech, so the total stays within budget.
    """
    kept = list(messages[-max_messages:]) if max_messages > 0 else []
    costs = [estimate_tokens(m.text) for m in kept]
    total = sum(costs)
    start = 0
    while total > max_tokens and len(kept) - start > 1:
        total -= costs[start]
        start += 1
    kept = kept[start:]
    if kept and total > max_tokens:
        newest = kept[-1]
        text = _keep_tail_within(newest.text, max_tokens)
        kept = [replace(newest, text=text)] if text else []
    return kept


@dataclass(slots=True)
class _OpenSegment:
    role: TranscriptRole
    parts: list[str]
    size: int
    last_delta_at: float

    def text(self) -> str:
        return "".join(self.parts)


@dataclass(slots=True)
class LiveContinuityEntry:
    """Local continuity record for one scope key.

    `grant_token`, `config_fingerprint` and `disclosure_epoch` describe the
    window that last settled the entry. `participant_tokens` maps each owner
    of a window here to the grant token they used. Under ``user``
    scope it holds only one user. `settled` is False until the first
    `record_window_closed`. An unsettled entry is never replayed.
    """

    messages: list[ContinuityMessage] = field(default_factory=list)
    last_session_id: str | None = None
    config_fingerprint: str = ""
    grant_token: int = 0
    disclosure_epoch: int = 0
    updated_at: float = 0.0
    settled: bool = False
    participant_tokens: dict[int, int] = field(default_factory=dict)
    open_segment: _OpenSegment | None = None

    def flush(self) -> None:
        """Seal the in-progress transcript segment into bounded history."""
        segment = self.open_segment
        self.open_segment = None
        if segment is None:
            return
        text = segment.text().strip()
        if text:
            self.messages.append(ContinuityMessage(role=segment.role, text=text))
            self.messages[:] = bound_messages(self.messages)

    def copy(self) -> LiveContinuityEntry:
        """Detached copy for inspection. The open segment is rendered, never shared."""
        segment = self.open_segment
        return replace(
            self,
            messages=list(self.messages),
            participant_tokens=dict(self.participant_tokens),
            open_segment=(
                None
                if segment is None
                else _OpenSegment(
                    segment.role,
                    list(segment.parts),
                    segment.size,
                    segment.last_delta_at,
                )
            ),
        )


class ConversationMemory:
    """Bounded local transcript history plus fork gating for Live windows.

    Scope ``"user"`` keys entries by ``(guild_id, user_id)``. Scope
    ``"channel"`` keys them by ``(guild_id, channel_id)`` and lets every
    consenting participant of a voice channel share one history.
    """

    def __init__(self, scope: ContextScope | None = None) -> None:
        resolved = (scope or Config.LIVE_CONTEXT_SCOPE or "user").strip().lower()
        if resolved not in ("user", "channel"):
            raise ValueError(f"Unknown continuity scope {resolved!r}")
        self.scope: ContextScope = resolved
        self._entries: dict[ScopeKey, LiveContinuityEntry] = {}
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ keys
    def key_for(
        self, guild_id: int, *, user_id: int, channel_id: int | None = None
    ) -> ScopeKey:
        """Scope key for a window owned by `user_id` in `channel_id`."""
        if self.scope == "user":
            return (guild_id, user_id)
        if channel_id is None:
            raise ValueError("channel scope requires a channel_id")
        return (guild_id, channel_id)

    def _owner_id(self, key: ScopeKey, user_id: int | None) -> int:
        if self.scope == "user":
            return key[1]
        if user_id is None:
            raise ValueError("channel scope requires the owner's user_id")
        return user_id

    # ------------------------------------------------------------ inspection
    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def __contains__(self, key: object) -> bool:
        with self._lock:
            return key in self._entries

    def entry(self, key: ScopeKey) -> LiveContinuityEntry | None:
        """Detached copy of the entry for `key`, if any."""
        with self._lock:
            entry = self._entries.get(key)
            return None if entry is None else entry.copy()

    # ----------------------------------------------------------- transcripts
    def record_transcript_delta(
        self,
        key: ScopeKey,
        role: TranscriptRole,
        delta: str,
        *,
        now: float | None = None,
        speaker: tuple[int, int] | None = None,
    ) -> None:
        """Merge `delta` into the open segment, or start a new one.

        A delta joins the open segment when the role matches and it arrives
        within `SEGMENT_GAP_S` of the previous delta. Otherwise the open
        segment is sealed and a new message starts. Whitespace-only deltas
        never start a segment, but are kept inside one, because they are
        word separators. `speaker` is the owner of the call and their grant
        token: from the first word on, only their withdrawal concerns it.
        """
        if not delta:
            return
        at = time.monotonic() if now is None else now
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None and speaker is not None:
                entry.participant_tokens[speaker[0]] = speaker[1]
            segment = entry.open_segment if entry is not None else None
            if (
                segment is not None
                and segment.role == role
                and at - segment.last_delta_at <= SEGMENT_GAP_S + 1e-9
            ):
                segment.parts.append(delta)
                segment.size += len(delta.encode("utf-8"))
                segment.last_delta_at = at
                if segment.size > _MAX_SEGMENT_BYTES:
                    tail = _keep_tail_within(segment.text(), MAX_CONTINUITY_TOKENS)
                    segment.parts = [tail]
                    segment.size = len(tail.encode("utf-8"))
                return
            if not delta.strip():
                return
            if entry is None:
                entry = LiveContinuityEntry(updated_at=at)
                if speaker is not None:
                    entry.participant_tokens[speaker[0]] = speaker[1]
                self._entries[key] = entry
            entry.flush()
            text = delta.lstrip()
            if len(text.encode("utf-8")) > _MAX_SEGMENT_BYTES:
                text = _keep_tail_within(text, MAX_CONTINUITY_TOKENS)
            entry.open_segment = _OpenSegment(
                role, [text], len(text.encode("utf-8")), at
            )

    def flush_transcript(self, key: ScopeKey) -> None:
        """Seal any in-progress segment for `key` into history."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                entry.flush()

    # ------------------------------------------------------------ settlement
    def record_window_closed(
        self,
        key: ScopeKey,
        result: WindowCloseResult,
        *,
        config_fingerprint: str,
        grant_token: int,
        disclosure_epoch: int,
        now: float,
        user_id: int | None = None,
    ) -> None:
        """Settle a closed window into continuity state.

        Quarantine, consent revocation and content rejection wipe the entry
        outright. Otherwise the transcript is sealed, and ``last_session_id``
        is kept only when the server finalized a stored session for a benign
        reason. Any other outcome forces a later window into ``input`` mode.
        """
        if (
            result.quarantined
            or result.local_reason in ("consent_revoked", "content")
            or result.server_reason == "content"
        ):
            self.wipe(key)
            return
        owner = self._owner_id(key, user_id)
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                entry = LiveContinuityEntry(updated_at=now)
                self._entries[key] = entry
            entry.flush()
            forkable = (
                result.stored
                and result.finalized
                and result.server_reason in FORKABLE_SERVER_REASONS
                and not result.quarantined
                and bool(result.session_id)
            )
            entry.last_session_id = result.session_id if forkable else None
            entry.config_fingerprint = config_fingerprint
            entry.grant_token = grant_token
            entry.disclosure_epoch = disclosure_epoch
            entry.updated_at = now
            entry.settled = True
            entry.participant_tokens[owner] = grant_token

    # ----------------------------------------------------------------- plans
    def build_continuity_plan(
        self,
        key: ScopeKey,
        *,
        store: bool,
        config_fingerprint: str,
        grant_token: int,
        disclosure_epoch: int,
        ttl_s: float,
        now: float,
        user_id: int | None = None,
    ) -> ContinuityPlan:
        """Decide how the next window for `key` restores prior context.

        ``fork`` is chosen only for a stored, finalized, fingerprint-matching
        session. It still carries ``initial_input`` so the provider can fall
        back once to fresh+input if the fork is refused.
        """
        fresh = ContinuityPlan(
            mode="fresh", store=store, config_fingerprint=config_fingerprint
        )
        owner = self._owner_id(key, user_id)
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return fresh
            if (
                not entry.settled
                or now - entry.updated_at > ttl_s
                or entry.disclosure_epoch != disclosure_epoch
            ):
                del self._entries[key]
                return fresh
            if entry.participant_tokens.get(owner, grant_token) != grant_token:
                # Revoked and re-granted. Revocation must break continuity.
                del self._entries[key]
                return fresh
            entry.flush()
            history = tuple(entry.messages)
            if (
                store
                and entry.last_session_id
                and entry.config_fingerprint == config_fingerprint
            ):
                return ContinuityPlan(
                    mode="fork",
                    fork_session_id=entry.last_session_id,
                    initial_input=history,
                    store=True,
                    config_fingerprint=config_fingerprint,
                )
            if history:
                return ContinuityPlan(
                    mode="input",
                    initial_input=history,
                    store=store,
                    config_fingerprint=config_fingerprint,
                )
            return fresh

    def contributors(self, key: ScopeKey) -> frozenset[int]:
        """Everyone whose calls are in this history."""
        with self._lock:
            entry = self._entries.get(key)
            return frozenset(entry.participant_tokens if entry else ())

    # ---------------------------------------------------------- invalidation
    def wipe(self, key: ScopeKey) -> None:
        """Remove every trace of `key`: messages, open segment and session id."""
        with self._lock:
            self._entries.pop(key, None)

    def clear_user(self, guild_id: int, user_id: int) -> set[ScopeKey]:
        """Forget `user_id` in `guild_id` and return removed keys.

        Under channel scope, any shared entry the user contributed to is
        wiped, because their speech is interleaved with everyone else's. So is
        any entry whose contributors are unknown.
        """
        with self._lock:
            doomed = {
                key
                for key, entry in self._entries.items()
                if key[0] == guild_id
                and (
                    (self.scope == "user" and key[1] == user_id)
                    or (
                        self.scope == "channel"
                        and (
                            user_id in entry.participant_tokens
                            or not entry.participant_tokens
                        )
                    )
                )
            }
            for key in doomed:
                del self._entries[key]
            return doomed

    def clear_guild(self, guild_id: int) -> None:
        """Forget all continuity for `guild_id`.

        Call this on a channel move, a disconnect, a disclosure change or
        session shutdown.
        """
        with self._lock:
            for key in [k for k in self._entries if k[0] == guild_id]:
                del self._entries[key]

    def invalidate_session_id(self, key: ScopeKey, *, wipe: bool = False) -> None:
        """Drop the forkable session id, keeping valid local messages.

        With ``wipe=True`` (quarantine) the whole entry goes.
        """
        if wipe:
            self.wipe(key)
            return
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                entry.last_session_id = None

    def evict_expired(
        self, *, now: float, ttl_s: float, exclude_key: ScopeKey | None = None
    ) -> int:
        """Expire idle entries, skipping history currently reused by an open window."""
        with self._lock:
            doomed = [
                key
                for key, entry in self._entries.items()
                if key != exclude_key
                and entry.settled
                and now - entry.updated_at > ttl_s
            ]
            for key in doomed:
                del self._entries[key]
            return len(doomed)
