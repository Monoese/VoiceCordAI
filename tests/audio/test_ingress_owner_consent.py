"""Standalone owner-consent fence tests for ``VoiceIngress``.

Kills double-mutant D1 (stripping both ingress owner consent checks: the
``_revoke`` listener drop and the ``write()`` snapshot check) without any
downstream ``OwnerStreamPump`` standing in front of the uplink.

Note: single-line mutants M10, M11, and M13 each remove only one of the layered
consent checks in ``ingress.py`` and remain covered by the other layer
(redundant defence in depth).
"""

from __future__ import annotations

import pytest

from src.audio.ingress import VoiceIngress
from src.bot.session.consent import ConsentRegistry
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
