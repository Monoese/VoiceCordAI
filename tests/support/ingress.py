"""Shared helpers for VoiceIngress / OwnerStreamPump tests."""

from __future__ import annotations

import asyncio
import struct
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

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
    sink,
    seq: int,
    *,
    uid: int = 1,
    ssrc: int = 7,
    ts=None,
    at=None,
    value=None,
    sound=None,
) -> None:
    packet = rtp(seq, ts, ssrc)
    sink.arrivals.record(packet, uid, time.monotonic() if at is None else at)
    sink.write(
        SimpleNamespace(id=uid),
        SimpleNamespace(
            packet=packet,
            pcm=sound or pcm(value if value is not None else seq * 100),
        ),
    )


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


def tick(clock, count: int = 1) -> None:
    """Drive a capture clock by hand: one call is 20 ms."""
    for _ in range(count):
        clock._tick()


def drain(queue) -> list:
    items = []
    while True:
        try:
            items.append(queue.get_nowait())
        except asyncio.QueueEmpty:
            return items


class BlockingModel:
    """A wake model that hears the word in every window and can hang in one."""

    def __init__(self, block_call):
        self.block_call = block_call
        self.entered = threading.Event()
        self.resume = threading.Event()
        self.samples = []
        self.threads = []
        self.reset = Mock()

    def score(self, samples):
        self.samples.append(samples.copy())
        self.threads.append(threading.get_ident())
        if len(self.samples) == self.block_call:
            self.entered.set()
            self.resume.wait(5)
        return 1.0
