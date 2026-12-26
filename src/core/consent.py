"""Guild-local capture permissions. Readers only load one immutable snapshot."""

from __future__ import annotations

import itertools
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence, Set
from dataclasses import dataclass, replace
from functools import partial
from types import MappingProxyType
from typing import Literal

type SpeakerSource = Literal["wake_word", "ptt"]  # What starts one speaker's window.
type Source = SpeakerSource | Literal["call"]  # Being in a shared call.
DISCLOSURE_LIVE_LOCAL = "live_local.v1"
DISCLOSURE_LIVE_STORED_LOCAL = "live_stored_local.v1"
_LIVE = {
    (False, False): "live.v1",
    (True, False): "live_stored.v1",
    (False, True): DISCLOSURE_LIVE_LOCAL,
    (True, True): DISCLOSURE_LIVE_STORED_LOCAL,
}
# People in a shared call agree to more: their voices are mixed into one stream.
_SHARED = {False: "shared.v1", True: "shared_stored.v1"}
_VERSIONS = frozenset({*_LIVE.values(), *_SHARED.values()})


def live_disclosure(*, stored: bool, local: bool) -> str:
    return _LIVE[stored, local]


def shared_disclosure(*, stored: bool) -> str:
    return _SHARED[stored]


def is_stored_disclosure(version: str) -> bool:
    return version in (_LIVE[True, False], _LIVE[True, True], _SHARED[True])


def is_local_disclosure(version: str) -> bool:
    return version in (_LIVE[False, True], _LIVE[True, True])


@dataclass(frozen=True, slots=True)
class ConsentGrant:
    user_id: int
    token: int
    granted_at: float  # Audio that arrived earlier is not covered.
    disclosure_version: str
    disclosure_epoch: int
    source: Source


@dataclass(frozen=True, slots=True)
class ConsentSnapshot:
    disclosure_version: str
    disclosure_epoch: int
    grants: Mapping[int, ConsentGrant]
    permits: Mapping[int, ConsentGrant]
    calls: Mapping[int, ConsentGrant] = MappingProxyType({})
    # Everybody who ever agreed to this disclosure epoch. Their words may still be
    # sent under it after they left, because taking part ends only the listening.
    agreed: frozenset[int] = frozenset()

    def get(self, user_id: int, source: Source = "wake_word") -> ConsentGrant | None:
        if source == "wake_word":
            return self.grants.get(user_id)
        if source == "ptt":
            return self.permits.get(user_id)
        return self.calls.get(user_id)


class ConsentRegistry:
    """Serialize mutations and the final publication of consent-bound output.

    publication_lock also coordinates synchronous revocation listeners. They
    may only detach buffers or signal workers. Never wait for DSP or a thread
    under this lock. The router reads snapshot without acquiring it.

    A failing listener never stops the others. Their errors then go to
    on_listener_error, still under the lock, so the owner can fence everything
    else before a new grant is issued.
    """

    def __init__(self, disclosure_version: str = "live.v1"):
        if disclosure_version not in _VERSIONS:
            raise ValueError("Unknown disclosure version")
        self.publication_lock = threading.RLock()
        self._tokens = itertools.count(1)
        self._ear_bound: set[int] = (
            set()
        )  # In a call by wake word: ends with that grant.
        self._clear_listeners: set[Callable[[], None]] = set()
        self._listeners: set[Callable[[ConsentGrant], None]] = set()
        self.on_listener_error: Callable[[Sequence[Exception]], None] | None = None
        self._snapshot = ConsentSnapshot(
            disclosure_version, 0, MappingProxyType({}), MappingProxyType({})
        )

    @property
    def snapshot(self) -> ConsentSnapshot:
        return self._snapshot

    @property
    def disclosure_epoch(self) -> int:
        return self._snapshot.disclosure_epoch

    @property
    def disclosure_version(self) -> str:
        return self._snapshot.disclosure_version

    def subscribe(self, on_revoke: Callable[[ConsentGrant], None]) -> None:
        with self.publication_lock:
            self._listeners.add(on_revoke)

    def unsubscribe(self, on_revoke: Callable[[ConsentGrant], None]) -> None:
        with self.publication_lock:
            self._listeners.discard(on_revoke)

    def subscribe_clear(self, callback: Callable[[], None]) -> None:
        """Clear also invalidates detached work with no remaining capture permit."""
        with self.publication_lock:
            self._clear_listeners.add(callback)

    def unsubscribe_clear(self, callback: Callable[[], None]) -> None:
        with self.publication_lock:
            self._clear_listeners.discard(callback)

    def _notify(
        self, *grants: ConsentGrant, first: Iterable[Callable[[], None]] = ()
    ) -> None:
        """Run `first`, then every listener for every grant, even if some raise."""
        listeners = tuple(self._listeners)
        errors: list[Exception] = []
        for call in (*first, *(partial(f, g) for g in grants for f in listeners)):
            try:
                call()
            except Exception as exc:
                errors.append(exc)
        if not errors:
            return
        if self.on_listener_error is None:
            raise ExceptionGroup("Revocation listeners failed", errors)
        self.on_listener_error(errors)

    def _change(
        self, user_id: int, source: SpeakerSource, *, issue: bool
    ) -> ConsentGrant | None:
        with self.publication_lock:
            snap = self._snapshot
            previous = snap.get(user_id, source)
            if not issue and previous is None:
                return None
            if issue and previous is not None and source == "wake_word":
                return previous  # Duplicate gateway add for the same reaction.
            entries = dict(snap.grants if source == "wake_word" else snap.permits)
            if issue:
                entries[user_id] = ConsentGrant(
                    user_id,
                    next(self._tokens),
                    time.monotonic(),
                    snap.disclosure_version,
                    snap.disclosure_epoch,
                    source,
                )
                snap = replace(snap, agreed=snap.agreed | {user_id})
            else:
                del entries[user_id]
            ended = [] if previous is None else [previous]
            if source == "wake_word":
                snap = replace(snap, grants=MappingProxyType(entries))
                if not issue:
                    snap, bound = self._without_ear_bound(snap, {user_id})
                    ended += bound
                self._snapshot = snap
            else:
                self._snapshot = replace(snap, permits=MappingProxyType(entries))
            self._notify(*ended)
            return entries[user_id] if issue else previous

    def grant(self, user_id: int) -> ConsentGrant:
        grant = self._change(user_id, "wake_word", issue=True)
        assert grant is not None
        return grant

    def issue_ptt_permit(self, user_id: int) -> ConsentGrant:
        grant = self._change(user_id, "ptt", issue=True)
        assert grant is not None
        return grant

    def revoke_sync(self, user_id: int) -> ConsentGrant | None:
        return self._change(user_id, "wake_word", issue=False)

    def revoke_ptt_permit_sync(self, user_id: int) -> ConsentGrant | None:
        return self._change(user_id, "ptt", issue=False)

    def retire_permit(self, grant_token: int) -> None:
        """Drop a push-to-talk permit whose request has been answered.

        Not a withdrawal: its capture has ended, so no listener runs.
        """
        with self.publication_lock:
            snap = self._snapshot
            kept = {u: p for u, p in snap.permits.items() if p.token != grant_token}
            if len(kept) < len(snap.permits):
                self._snapshot = replace(snap, permits=MappingProxyType(kept))

    def join_call(
        self, user_id: int, *, ear_token: int | None = None, called: bool = False
    ) -> ConsentGrant | None:
        """Allow this person's voice in the shared call, until `leave_call_sync`.

        `ear_token` is the wake-word grant they take part with. The permit then ends
        together with that grant, until they also join by button (no token).
        None if that grant is gone. `called`: they just said the wake word, so the
        permit also covers what the ear heard since. Otherwise it starts now.
        """
        with self.publication_lock:
            snap = self._snapshot
            ear = snap.grants.get(user_id)
            if called and ear_token is None:
                return None  # Only somebody's 👂 can have heard the word.
            if ear_token is not None and (ear is None or ear.token != ear_token):
                return None
            if (current := snap.calls.get(user_id)) is not None:
                if ear_token is None:
                    self._ear_bound.discard(user_id)
                return current
            permit = ConsentGrant(
                user_id,
                next(self._tokens),
                ear.granted_at
                if called and ear_token is not None and ear is not None
                else time.monotonic(),
                snap.disclosure_version,
                snap.disclosure_epoch,
                "call",
            )
            if ear_token is not None:
                self._ear_bound.add(user_id)
            self._snapshot = replace(
                snap,
                calls=MappingProxyType({**snap.calls, user_id: permit}),
                agreed=snap.agreed | {user_id},
            )
            return permit

    def leave_call_sync(self, user_id: int) -> ConsentGrant | None:
        with self.publication_lock:
            snap = self._snapshot
            permit = snap.calls.get(user_id)
            if permit is None:
                return None
            self._snapshot = self._without_calls(snap, {user_id})
            self._notify(permit)
            return permit

    def _without_calls(self, snap: ConsentSnapshot, users: Set[int]) -> ConsentSnapshot:
        self._ear_bound.difference_update(users)
        kept = {u: p for u, p in snap.calls.items() if u not in users}
        return replace(snap, calls=MappingProxyType(kept))

    def _without_ear_bound(
        self, snap: ConsentSnapshot, users: Set[int]
    ) -> tuple[ConsentSnapshot, list[ConsentGrant]]:
        bound = self._ear_bound.intersection(users)
        ended = [snap.calls[u] for u in bound]
        return self._without_calls(snap, bound), ended

    def _clear(self, version: str, epoch: int) -> None:
        old = self._snapshot
        self._snapshot = ConsentSnapshot(
            version,
            epoch,
            MappingProxyType({}),
            MappingProxyType({}),
            agreed=old.agreed if epoch == old.disclosure_epoch else frozenset(),
        )
        self._ear_bound.clear()
        self._notify(
            *old.grants.values(),
            *old.permits.values(),
            *old.calls.values(),
            first=tuple(self._clear_listeners),
        )

    def revoke_all_sync(self) -> None:
        with self.publication_lock:
            self._clear(self.disclosure_version, self.disclosure_epoch)

    def revoke_all_grants_sync(self) -> tuple[ConsentGrant, ...]:
        """Revoke every wake-word grant, and the calls joined with it."""
        with self.publication_lock:
            snap = self._snapshot
            old = tuple(snap.grants.values())
            if not old:
                return ()
            snap = replace(snap, grants=MappingProxyType({}))
            self._snapshot, bound = self._without_ear_bound(snap, snap.calls.keys())
            self._notify(*old, *bound)
            return old

    def advance_disclosure_epoch(self, version: str) -> int:
        if version not in _VERSIONS:
            raise ValueError("Unknown disclosure version")
        with self.publication_lock:
            self._clear(version, self.disclosure_epoch + 1)
            return self.disclosure_epoch
