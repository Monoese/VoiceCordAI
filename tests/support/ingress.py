"""Shared helpers for VoiceIngress / OwnerStreamPump tests."""

from __future__ import annotations

import struct
import time
from types import SimpleNamespace

from discord.ext.voice_recv.rtp import RTPPacket

from src.audio.contracts import CaptureIdentity


def rtp(seq: int, ts: int | None = None, ssrc: int = 7) -> RTPPacket:
    ts = ts if ts is not None else seq * 960
    packet = RTPPacket(
        struct.pack(">BBHII", 128, 120, seq & 65535, ts & 0xFFFFFFFF, ssrc)
    )
    packet.decrypted_data = b"opus"
    return packet


def pcm(value: int) -> bytes:
    return struct.pack("<h", value) * 1920


def write(
    sink, seq: int, *, uid: int = 1, ssrc: int = 7, ts=None, at=None, value=None
) -> None:
    packet = rtp(seq, ts, ssrc)
    sink.arrivals.record(packet, uid, time.monotonic() if at is None else at)
    sink.write(
        SimpleNamespace(id=uid),
        SimpleNamespace(
            packet=packet,
            pcm=pcm(value if value is not None else seq * 100),
        ),
    )


def write_turn(sink, user, data) -> None:
    """Simulate the receive adapter's packet attribution for Turn marker frames."""
    packet = rtp(1)
    sink.arrivals.record(packet, user.id, time.monotonic())
    sink.write(user, SimpleNamespace(packet=packet, pcm=data.pcm))


def identity(sink, grant, seq: int = 0) -> CaptureIdentity:
    return CaptureIdentity(
        10,
        20,
        sink.reader_epoch,
        grant.user_id,
        grant.source,
        grant.token,
        grant.disclosure_epoch,
        grant.granted_at,
        seq,
    )
