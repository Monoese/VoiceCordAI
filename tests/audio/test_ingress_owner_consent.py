"""Standalone owner-consent fence tests for ``VoiceIngress``.

Kills double-mutant D1 (stripping both ingress owner consent checks: the
``_revoke`` listener drop and the ``write()`` snapshot check) without any
downstream ``OwnerStreamPump`` standing in front of the uplink.

Note: single-line mutants M10, M11, and M13 each remove only one of the layered
consent checks in ``ingress.py`` and remain covered by the other layer
(redundant defence in depth).
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from src.audio.ingress import VoiceIngress
from src.core.consent import ConsentRegistry
from tests.support.ingress import identity, write


@pytest.mark.parametrize("source", ["wake_word", "ptt"])
def test_ingress_drops_owner_audio_after_revoke_standalone(source: str):
    """Kills D1: standalone VoiceIngress drops owner audio immediately on revoke."""
    registry = ConsentRegistry("live.v1")
    ingress = VoiceIngress(registry, reader_epoch=1)
    uid = 1
    try:
        grant = (
            registry.grant(uid)
            if source == "wake_word"
            else registry.issue_ptt_permit(uid)
        )
        owner = ingress.open_owner(identity(ingress, grant))

        write(ingress, seq=1, uid=uid, at=grant.granted_at + 0.02)
        assert len(owner.pending) == 1
        owner.pending.clear()

        if source == "wake_word":
            registry.revoke_sync(uid)
        else:
            registry.revoke_ptt_permit_sync(uid)

        write(ingress, seq=2, uid=uid, at=grant.granted_at + 0.04)
        assert len(owner.pending) == 0
    finally:
        ingress.cleanup()


def test_every_speaker_has_a_queue_of_their_own():
    registry = ConsentRegistry("live.v1")
    ingress = VoiceIngress(registry, reader_epoch=1)
    try:
        permits = {uid: registry.join_call(uid) for uid in (1, 2)}
        owners = {
            uid: ingress.open_owner(identity(ingress, permit))
            for uid, permit in permits.items()
        }
        for uid in (1, 2, 3):  # 3 never joined.
            write(ingress, seq=uid, uid=uid, ssrc=uid)
        assert {uid: [p.seq for p in q.pending] for uid, q in owners.items()} == {
            1: [1],
            2: [2],
        }
        registry.leave_call_sync(1)
        assert not owners[1].pending and owners[2].pending
        write(ingress, seq=4, uid=1, ssrc=1)
        write(ingress, seq=5, uid=2, ssrc=2)
        assert not owners[1].pending and len(owners[2].pending) == 2
        # Closing an old queue must not touch the one that replaced it.
        fresh = ingress.open_owner(identity(ingress, registry.join_call(1)))
        ingress.close_owner(owners[1])
        write(ingress, seq=6, uid=1, ssrc=1)
        assert [p.seq for p in fresh.pending] == [6]
    finally:
        ingress.cleanup()
    assert not fresh.pending and not owners[2].pending


@pytest.mark.parametrize("scanned_after_word", [0, 1])
def test_a_window_goes_on_right_after_what_the_ear_heard(scanned_after_word: int):
    """A packet still in the decoder when the wake word counts must not be lost."""
    registry = ConsentRegistry("live.v1")
    ingress = VoiceIngress(registry, reader_epoch=1)
    try:
        grant = registry.grant(1)
        ingress.add_scan(grant)
        for seq in range(1, 2 + scanned_after_word):
            write(ingress, seq, at=grant.granted_at + seq * 0.02)
        opened = replace(identity(ingress, grant), captured_at=grant.granted_at + 1)
        owner = ingress.open_owner(opened, after_seq=1)
        assert len(owner.prefix) == scanned_after_word
        write(ingress, 9, at=grant.granted_at + 0.5)
        assert [packet.seq for packet in owner.pending] == [9]
    finally:
        ingress.cleanup()
