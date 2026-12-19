"""Guild-local capture permissions. Readers only load one immutable snapshot."""

from __future__ import annotations

import itertools
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Literal

type Source = Literal["wake_word", "ptt"]
_VERSIONS = {"turn.v1", "live.v1", "live_stored.v1"}


@dataclass(frozen=True, slots=True)
class ConsentGrant:
    user_id: int
    token: int
    granted_at: float
    disclosure_version: str
    disclosure_epoch: int
    source: Source


@dataclass(frozen=True, slots=True)
class ConsentSnapshot:
    disclosure_version: str
    disclosure_epoch: int
    grants: Mapping[int, ConsentGrant]
    permits: Mapping[int, ConsentGrant]

    def get(self, user_id: int, source: Source = "wake_word") -> ConsentGrant | None:
        if source == "wake_word":
            return self.grants.get(user_id)
        if source == "ptt":
            return self.permits.get(user_id)
        return None


class ConsentRegistry:
    """Serialize mutations and the final publication of consent-bound output.

    publication_lock also coordinates synchronous revocation listeners. They
    may only detach buffers or signal workers. Never wait for DSP or a thread
    under this lock. The router reads snapshot without acquiring it.
    """

    def __init__(self, disclosure_version: str = "turn.v1"):
        if disclosure_version not in _VERSIONS:
            raise ValueError("Unknown disclosure version")
        self.publication_lock = threading.RLock()
        self._tokens = itertools.count(1)
        self._listeners: set[Callable[[ConsentGrant], None]] = set()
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

    def _notify(self, grant: ConsentGrant) -> None:
        for listener in tuple(self._listeners):
            listener(grant)

    def _change(
        self, user_id: int, source: Source, *, issue: bool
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
            else:
                del entries[user_id]
            if source == "wake_word":
                self._snapshot = replace(snap, grants=MappingProxyType(entries))
            else:
                self._snapshot = replace(snap, permits=MappingProxyType(entries))
            if previous is not None:
                self._notify(previous)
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

    def _clear(self, version: str, epoch: int) -> None:
        old = self._snapshot
        self._snapshot = ConsentSnapshot(
            version, epoch, MappingProxyType({}), MappingProxyType({})
        )
        for grant in (*old.grants.values(), *old.permits.values()):
            self._notify(grant)

    def revoke_all_sync(self) -> None:
        with self.publication_lock:
            self._clear(self.disclosure_version, self.disclosure_epoch)

    def revoke_all_grants_sync(self) -> tuple[ConsentGrant, ...]:
        """Revoke every wake-word grant; PTT permits and the epoch are unchanged."""
        with self.publication_lock:
            snap = self._snapshot
            old = tuple(snap.grants.values())
            if not old:
                return ()
            self._snapshot = replace(snap, grants=MappingProxyType({}))
            for grant in old:
                self._notify(grant)
            return old

    def advance_disclosure_epoch(self, version: str) -> int:
        if version not in _VERSIONS:
            raise ValueError("Unknown disclosure version")
        with self.publication_lock:
            self._clear(version, self.disclosure_epoch + 1)
            return self.disclosure_epoch
