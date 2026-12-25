"""Shared helpers for VoiceIngress / OwnerStreamPump tests."""

from __future__ import annotations

import struct
import threading
import time
from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from discord.ext.voice_recv.rtp import RTPPacket

from src.audio.contracts import CaptureIdentity
from src.config.config import Config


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


class BlockingModel:
    """Mirror the state left behind by openwakeword 0.4's partial reset."""

    def __init__(self, block_call):
        self.block_call = block_call
        self.entered = threading.Event()
        self.resume = threading.Event()
        self.samples = []
        self.threads = []
        self.reset = Mock()
        self.preprocessor = SimpleNamespace(
            raw_data_buffer=deque(),
            accumulated_samples=0,
            feature_buffer=np.zeros(3),
            melspectrogram_buffer=np.ones(3),
        )
        self.vad = SimpleNamespace(prediction_buffer=deque(), reset_states=Mock())

    def predict(self, samples):
        self.samples.append(samples.copy())
        self.threads.append(threading.get_ident())
        self.preprocessor.raw_data_buffer.append(1)
        self.preprocessor.accumulated_samples = 1280
        self.preprocessor.feature_buffer.fill(7)
        self.preprocessor.melspectrogram_buffer.fill(8)
        self.vad.prediction_buffer.append(1)
        if len(self.samples) == self.block_call:
            self.entered.set()
            self.resume.wait(5)
        return {Config.WAKE_WORD_MODEL_PATH.stem: 1.0}

    def assert_reset(self):
        assert self.reset.called and self.vad.reset_states.called
        assert not self.preprocessor.raw_data_buffer and not self.vad.prediction_buffer
        assert self.preprocessor.accumulated_samples == 0
        assert not np.any(self.preprocessor.feature_buffer)
        assert np.all(self.preprocessor.melspectrogram_buffer == 1)
