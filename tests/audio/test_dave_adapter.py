"""
Focused regression tests for the in-repo Discord DAVE inbound receive adapter.
"""

from __future__ import annotations

import asyncio
import struct
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import davey
import discord
import numpy as np
import pytest
from discord.ext import voice_recv
from discord.ext.voice_recv import reader as voice_recv_reader
from discord.ext.voice_recv import router as voice_recv_router
from discord.ext.voice_recv.buffer import HeapJitterBuffer
from discord.ext.voice_recv.opus import PacketDecoder
from discord.ext.voice_recv.rtp import RTPPacket
from discord.voice_state import ConnectionFlowState, VoiceConnectionState

from nacl.secret import Aead

from src.audio import dave_adapter
from src.audio.dave_adapter import (
    EXPECTED_DAVE_PACKAGE_VERSIONS,
    OPUS_SILENCE_FRAME,
    decrypt_inbound_rtp_packet,
    install_dave_receive_adapter,
    retire_voice_client,
    strip_rtp_padding,
    verify_dave_receive_environment,
)
from src.audio.ingress import VoiceIngress
from src.audio.opus import verify_opus_available
from src.core.consent import ConsentRegistry
from tests.support.ingress import identity, rtp


def make_packet(
    payload: bytes | None,
    *,
    ssrc: int = 12345,
    padding: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        ssrc=ssrc,
        decrypted_data=payload,
        padding=padding,
    )


def make_voice_client(
    *,
    protocol_version: int = 1,
    dave_session: object | None = None,
    ssrc_to_id: dict[int, int] | None = None,
    has_connection: bool = True,
) -> SimpleNamespace:
    conn = (
        SimpleNamespace(
            dave_protocol_version=protocol_version,
            dave_session=dave_session,
        )
        if has_connection
        else None
    )
    return SimpleNamespace(
        _connection=conn,
        _ssrc_to_id={12345: 987654321} if ssrc_to_id is None else ssrc_to_id,
    )


class TestDAVEVersionGuardAndInstall:
    def test_verify_dave_receive_environment_accepts_exact_pins(self):
        with patch(
            "src.audio.dave_adapter.importlib.metadata.version",
            side_effect=lambda name: EXPECTED_DAVE_PACKAGE_VERSIONS[name],
        ):
            verify_dave_receive_environment()

    def test_verify_dave_receive_environment_rejects_davey_0_2(self):
        bad_versions = dict(EXPECTED_DAVE_PACKAGE_VERSIONS)
        bad_versions["davey"] = "0.2.0"
        with (
            patch(
                "src.audio.dave_adapter.importlib.metadata.version",
                side_effect=lambda name: bad_versions[name],
            ),
            pytest.raises(RuntimeError, match=r"davey==0\.2\.0"),
        ):
            verify_dave_receive_environment()

    def test_install_dave_receive_adapter_is_idempotent_and_gates_feed_rtp(self):
        original = voice_recv_router.PacketRouter.feed_rtp
        try:
            # Install fresh wrapper over a fake underlying feed_rtp
            forwarded: list[object] = []

            def fake_feed_rtp(self, packet):
                forwarded.append(packet)

            voice_recv_router.PacketRouter.feed_rtp = fake_feed_rtp  # type: ignore[method-assign]

            install_dave_receive_adapter()
            first_wrapped = voice_recv_router.PacketRouter.feed_rtp
            install_dave_receive_adapter()
            assert voice_recv_router.PacketRouter.feed_rtp is first_wrapped

            # Negotiated DAVE with no session -> must be dropped before Opus/decoder
            vc = make_voice_client(protocol_version=1, dave_session=None)
            fake_router = SimpleNamespace(reader=SimpleNamespace(voice_client=vc))
            pkt_blocked = make_packet(b"\xde\xad\xbe\xef")
            first_wrapped(fake_router, pkt_blocked)
            assert forwarded == []

            # Ready session with valid decrypt -> decrypted payload forwarded
            session = MagicMock()
            session.ready = True
            session.decrypt.return_value = b"opus-plaintext"
            vc._connection.dave_session = session

            pkt_ok = make_packet(b"dave-ciphertext")
            first_wrapped(fake_router, pkt_ok)
            assert forwarded == [pkt_ok]
            assert pkt_ok.decrypted_data == b"opus-plaintext"
            session.decrypt.assert_called_once_with(
                987654321, davey.MediaType.audio, b"dave-ciphertext"
            )
        finally:
            voice_recv_router.PacketRouter.feed_rtp = original  # type: ignore[method-assign]


class TestDAVEPaddingAndDecryptRules:
    def test_strip_rtp_padding_valid_and_malformed(self):
        # Unpadded payload unchanged
        assert strip_rtp_padding(b"\x01\x02\x03", False) == b"\x01\x02\x03"
        # Valid 2-byte RFC 3550 padding removed
        assert strip_rtp_padding(b"\x01\x02\x00\x02", True) == b"\x01\x02"
        # Malformed: zero padding length -> dropped
        assert strip_rtp_padding(b"\x01\x02\x00", True) is None
        # Malformed: padding length > payload length -> dropped
        assert strip_rtp_padding(b"\x01\x02\x09", True) is None
        # Malformed: padding consumes entire payload (0 bytes left) -> dropped
        assert strip_rtp_padding(b"\x00\x00\x03", True) is None
        # Empty payload -> dropped
        assert strip_rtp_padding(b"", False) is None
        assert strip_rtp_padding(b"", True) is None

    def test_protocol_0_passthrough_with_and_without_padding(self):
        vc = make_voice_client(protocol_version=0, dave_session=None, ssrc_to_id={})
        pkt = make_packet(b"plain-opus\x00\x00\x03", padding=True)

        assert decrypt_inbound_rtp_packet(pkt, vc) is True
        assert pkt.decrypted_data == b"plain-opus"
        assert pkt.padding is False

    def test_opus_silence_passthrough_even_when_dave_unready_or_unknown_speaker(self):
        vc = make_voice_client(protocol_version=1, dave_session=None, ssrc_to_id={})
        pkt = make_packet(OPUS_SILENCE_FRAME)

        assert decrypt_inbound_rtp_packet(pkt, vc) is True
        assert pkt.decrypted_data == OPUS_SILENCE_FRAME

    def test_opus_silence_after_stripping_valid_padding_passes_through(self):
        vc = make_voice_client(protocol_version=1, dave_session=None, ssrc_to_id={})
        pkt = make_packet(OPUS_SILENCE_FRAME + b"\x00\x02", padding=True)

        assert decrypt_inbound_rtp_packet(pkt, vc) is True
        assert pkt.decrypted_data == OPUS_SILENCE_FRAME

    def test_malformed_padding_dropped_before_dave_and_opus(self):
        session = MagicMock()
        session.ready = True
        vc = make_voice_client(protocol_version=1, dave_session=session)
        pkt = make_packet(b"\xaa\xbb\x00", padding=True)

        assert decrypt_inbound_rtp_packet(pkt, vc) is False
        session.decrypt.assert_not_called()

    def test_bandwidth_probes_are_dropped_without_a_log_line(self, caplog):
        caplog.set_level("DEBUG")
        vc = make_voice_client(protocol_version=1, dave_session=MagicMock())
        probe = make_packet(b"\x00\x00\x03", padding=True)
        assert decrypt_inbound_rtp_packet(probe, vc) is False
        assert not caplog.records
        for malformed in (b"\x01\x00", b"\x01\x09", b""):
            packet = make_packet(malformed, padding=True)
            assert decrypt_inbound_rtp_packet(packet, vc) is False
        assert len(caplog.records) == 3

    def test_decryption_failure_logs_only_the_exception_type(self, caplog):
        caplog.set_level("DEBUG")
        session = MagicMock(ready=True)
        session.decrypt.side_effect = ValueError("SECRETMARKER")
        vc = make_voice_client(dave_session=session, ssrc_to_id={12345: 7})
        assert decrypt_inbound_rtp_packet(make_packet(b"ciphertext"), vc) is False
        assert "ValueError" in caplog.text and "SECRETMARKER" not in caplog.text

    def test_negotiated_dave_with_no_session_dropped(self):
        vc = make_voice_client(protocol_version=1, dave_session=None)
        pkt = make_packet(b"ciphertext")
        assert decrypt_inbound_rtp_packet(pkt, vc) is False

    def test_negotiated_dave_with_unready_session_dropped(self):
        session = MagicMock()
        session.ready = False
        vc = make_voice_client(protocol_version=1, dave_session=session)
        pkt = make_packet(b"ciphertext")

        assert decrypt_inbound_rtp_packet(pkt, vc) is False
        session.decrypt.assert_not_called()

    def test_unknown_speaker_ssrc_dropped(self):
        session = MagicMock()
        session.ready = True
        vc = make_voice_client(
            protocol_version=1, dave_session=session, ssrc_to_id={99999: 111}
        )
        pkt = make_packet(b"ciphertext", ssrc=12345)

        assert decrypt_inbound_rtp_packet(pkt, vc) is False
        session.decrypt.assert_not_called()

    def test_decryption_failure_dropped(self):
        session = MagicMock()
        session.ready = True
        session.decrypt.side_effect = ValueError("Failed to decrypt")
        vc = make_voice_client(protocol_version=1, dave_session=session)
        pkt = make_packet(b"bad-ciphertext")

        assert decrypt_inbound_rtp_packet(pkt, vc) is False
        session.decrypt.assert_called_once()

    def test_padded_dave_packet_strips_padding_before_decrypt_and_tracks_live_session(
        self,
    ):
        session1 = MagicMock()
        session1.ready = True
        session1.decrypt.return_value = b"plaintext-1"

        session2 = MagicMock()
        session2.ready = True
        session2.decrypt.return_value = b"plaintext-2"

        vc = make_voice_client(protocol_version=1, dave_session=session1)

        pkt1 = make_packet(b"cipher-1\x00\x02", padding=True)
        assert decrypt_inbound_rtp_packet(pkt1, vc) is True
        assert pkt1.decrypted_data == b"plaintext-1"
        session1.decrypt.assert_called_once_with(
            987654321, davey.MediaType.audio, b"cipher-1"
        )

        # Live session swap (e.g. reinit/transition) takes effect immediately
        vc._connection.dave_session = session2
        pkt2 = make_packet(b"cipher-2")
        assert decrypt_inbound_rtp_packet(pkt2, vc) is True
        assert pkt2.decrypted_data == b"plaintext-2"
        session2.decrypt.assert_called_once_with(
            987654321, davey.MediaType.audio, b"cipher-2"
        )


class FakeVoiceConnection:
    """The part of discord.py's connection state a real `AudioReader` uses."""

    endpoint_ip, voice_port = "127.0.0.1", 9
    dave_protocol_version, dave_session = 0, None
    mode, secret_key = "aead_xchacha20_poly1305_rtpsize", bytes(32)

    def __init__(self) -> None:
        self.callbacks: list = []
        self.socket = MagicMock()

    def is_connected(self) -> bool:
        return True

    def wait(self, timeout=None) -> bool:
        return True

    def add_socket_listener(self, callback) -> None:
        self.callbacks.append(callback)

    def remove_socket_listener(self, callback) -> None:
        self.callbacks.remove(callback)


class FakeRecvClient(voice_recv.VoiceRecvClient):
    def create_connection_state(self):
        self.fake_connection = FakeVoiceConnection()
        return self.fake_connection

    def map_speaker(self, user_id: int, ssrc: int) -> None:
        self._add_ssrc(user_id, ssrc)

    def unmap_speaker(self, user_id: int) -> None:
        self._remove_ssrc(user_id=user_id)

    def speakers(self) -> dict[int, int]:
        return dict(self._ssrc_to_id)

    def router(self) -> voice_recv_router.PacketRouter:
        return self._reader.packet_router


class PollingConnection(VoiceConnectionState):
    def poll_with(self, task: asyncio.Task) -> None:
        self._runner = task


class OrphanClient(voice_recv.VoiceRecvClient):
    """A connected client on discord.py's real connection state machine."""

    stop = MagicMock()

    def create_connection_state(self):
        self.connection = PollingConnection(self)
        return self.connection


class NullSink(voice_recv.AudioSink):
    def wants_opus(self) -> bool:
        return True

    def write(self, user, data) -> None:
        pass

    def cleanup(self) -> None:
        pass


@pytest.fixture
def recv_client():
    install_dave_receive_adapter()  # Idempotent, as in a running bot.
    client = FakeRecvClient(MagicMock(), MagicMock())
    yield client
    client.stop_listening()


def test_quick_reader_restarts_never_orphan_the_new_reader(recv_client):
    """A provider switch stops one reader and starts the next in the same tick.

    The library let the exiting router detach its successor, which then kept
    decrypting every packet first and left all later readers deaf.
    """
    connection = recv_client.fake_connection
    recv_client.listen(NullSink())
    for _ in range(30):
        recv_client.stop_listening()
        stopped = threading.Event()
        recv_client.listen(NullSink(), after=lambda _error, e=stopped: e.set())
        time.sleep(0.003)  # Let the previous router finish exiting.
        assert recv_client.is_listening() and not stopped.is_set()
        assert len(connection.callbacks) == 1
    recv_client.stop_listening()
    assert connection.callbacks == []


def test_failed_router_still_stops_and_reports_its_own_reader(recv_client):
    reported: list[Exception | None] = []
    done = threading.Event()

    def after(error: Exception | None) -> None:
        reported.append(error)
        done.set()

    def fail_once_started(router) -> None:
        while not router.reader.active:
            time.sleep(0.001)
        raise ValueError("secret")

    with patch.object(dave_adapter, "_route_packets", fail_once_started):
        recv_client.listen(NullSink(), after=after)
        assert done.wait(2)
    assert isinstance(reported[0], ValueError)
    assert not recv_client.is_listening()
    recv_client.listen(NullSink())  # A replacement reader can attach.
    assert recv_client.is_listening()


def test_refused_keepalive_does_not_spin_and_exits_on_stop(recv_client):
    """macOS refuses `sendto` on a connected UDP socket every time."""
    sendto = recv_client.fake_connection.socket.sendto
    sendto.side_effect = OSError(56, "Socket is already connected")
    keepalive = voice_recv_reader.UDPKeepAlive(recv_client)
    keepalive.start()
    time.sleep(0.05)
    assert sendto.call_count == 1
    keepalive.stop()
    keepalive.join(1)
    assert not keepalive.is_alive()


def test_reader_that_fails_while_starting_is_stopped(recv_client):
    """The library ignored a stop until its last startup line, leaving a dead reader."""
    done = threading.Event()
    original = voice_recv_reader.UDPKeepAlive.start

    def slow_start(keepalive) -> None:
        original(keepalive)
        while keepalive.voice_client.pending_error.reader.error is None:
            time.sleep(0.001)

    def fail(router) -> None:
        recv_client.pending_error = SimpleNamespace(reader=router.reader)
        raise ValueError("secret")

    with (
        patch.object(dave_adapter, "_route_packets", fail),
        patch.object(voice_recv_reader.UDPKeepAlive, "start", slow_start),
    ):
        recv_client.pending_error = SimpleNamespace(reader=SimpleNamespace(error=None))
        recv_client.listen(NullSink(), after=lambda _error: done.set())
    assert done.wait(2)
    assert not recv_client.is_listening()
    assert recv_client.fake_connection.callbacks == []


def test_reader_threads_exit_after_stop(recv_client):
    before = threading.active_count()
    for _ in range(30):
        recv_client.listen(NullSink())
        recv_client.stop_listening()
    deadline = time.monotonic() + 3
    while threading.active_count() > before and time.monotonic() < deadline:
        time.sleep(0.02)
    assert threading.active_count() <= before


def _wire(seq: int, opus: bytes) -> bytes:
    header = struct.pack("!BBHII", 0x80, 0x78, seq & 0xFFFF, seq * 960, 99)
    nonce = seq.to_bytes(4, "big")
    key = FakeVoiceConnection.secret_key
    sealed = Aead(key).encrypt(opus, header, nonce + bytes(20)).ciphertext
    return header + sealed + nonce


@pytest.fixture
def encoded_tone():
    verify_opus_available()
    tone = (np.sin(np.arange(960) / 9) * 12000).astype("<i2").repeat(2).tobytes()
    return discord.opus.Encoder().encode(tone, 960)


@pytest.fixture
def incoming(recv_client, encoded_tone):
    """Pace the socket by actual router writes, not sleeps."""
    sink = VoiceIngress(ConsentRegistry(), reader_epoch=1)
    delivered = threading.Event()
    write = sink.write

    def record(user, data):
        write(user, data)
        delivered.set()

    sink.write = record
    recv_client.guild.get_member.return_value = SimpleNamespace(id=7)
    recv_client.listen(sink)
    recv_client.map_speaker(7, 99)
    receive = recv_client.fake_connection.callbacks[0]

    def send(seq, opus=encoded_tone, *, expect_write=True):
        delivered.clear()
        receive(_wire(seq, opus))
        if expect_write:
            assert delivered.wait(1), f"Router stalled after packet {seq}"

    return sink, send


@pytest.mark.parametrize(
    "arrivals, expected",
    [
        ([1, 2, 4, 5], [1, 2, 4, 5]),  # 5 is the last word, not expendable.
        ([1, 2, 4, 5, 6, 8, 9], [1, 2, 4, 5, 6, 8, 9]),
        ([1, 2, 6, 7, 8], [1, 2, 6, 7, 8]),
        ([1, 2, 5, 4, 6], [1, 2, 4, 5, 6]),  # Reorder within lookahead.
        ([1, 2, 4, 5, 3, 6], [1, 2, 4, 5, 6]),  # 3 is now too late.
        ([65533, 65534, 65536, 65537], [65533, 65534, 0, 1]),
        # Zero arrives ahead of 65535. Only 65534 is missing.
        ([65532, 65533, 65536, 65535, 65537], [65532, 65533, 65535, 0, 1]),
    ],
)
def test_router_loses_only_missing_or_late_speech(incoming, arrivals, expected):
    sink, send = incoming
    owner = sink.open_owner(identity(sink, sink.registry.issue_ptt_permit(7)))
    for seq in arrivals:
        send(seq, expect_write=seq != arrivals[0] and (seq & 0xFFFF) in expected)
    for seq in range(arrivals[-1] + 1, arrivals[-1] + 6):
        send(seq, OPUS_SILENCE_FRAME)

    tail = [(arrivals[-1] + n) & 0xFFFF for n in range(1, 5)]
    assert [p.seq for p in owner.pending] == expected + tail
    assert (
        np.abs(np.frombuffer(owner.pending[len(expected) - 1].pcm, "<i2")).max() > 1000
    )


def test_stop_while_decoding_after_a_gap_does_not_deliver_late(incoming, recv_client):
    sink, send = incoming
    owner = sink.open_owner(identity(sink, sink.registry.issue_ptt_permit(7)))
    send(1, expect_write=False)
    send(2)
    send(4)

    router = recv_client.router()
    decoder = router.get_decoder(99)
    pop = decoder.pop_data
    decoded, resume = threading.Event(), threading.Event()

    def delayed_pop():
        data = pop()
        decoded.set()
        assert resume.wait(2)
        return data

    decoder.pop_data = delayed_pop
    try:
        send(5, expect_write=False)
        assert decoded.wait(1)
        router.stop()
    finally:
        resume.set()
    router.join(2)
    assert not router.is_alive() and router.reader.error is None
    assert [p.seq for p in owner.pending] == [1, 2]


def test_grant_changes_while_speech_is_waiting_after_a_gap(incoming):
    sink, send = incoming
    old = sink.open_owner(identity(sink, sink.registry.issue_ptt_permit(7)))
    send(1, expect_write=False)
    send(2)
    send(4)
    assert [p.seq for p in old.pending] == [1, 2]

    sink.registry.revoke_ptt_permit_sync(7)
    new = sink.open_owner(identity(sink, sink.registry.issue_ptt_permit(7)))
    send(5, OPUS_SILENCE_FRAME)  # 4 is decoded now, under a different grant.
    send(6, OPUS_SILENCE_FRAME)
    assert not old.pending
    assert [p.seq for p in new.pending] == [5]
    assert not any(new.pending[0].pcm)  # No Opus tail from 4.


@pytest.mark.parametrize("late_decrypt", [False, True])
def test_audio_from_before_a_permit_never_reaches_the_owner_queue(
    recv_client, late_decrypt, encoded_tone
):
    """Neither a packet delayed in decryption nor the Opus tail may cross the grant."""
    loud = _wire(1, encoded_tone)

    registry = ConsentRegistry("live.v1")
    sink = VoiceIngress(registry, reader_epoch=1)
    member = SimpleNamespace(id=7)
    recv_client.guild.get_member.return_value = member
    recv_client.listen(sink)
    recv_client.map_speaker(7, 99)
    receive = recv_client.fake_connection.callbacks[0]

    def open_owner():
        permit = registry.issue_ptt_permit(7)
        return sink.open_owner(identity(sink, permit))

    if late_decrypt:
        decryptor = receive.__self__.decryptor
        decrypt, box = decryptor.decrypt_rtp, []

        def during_decrypt(packet):
            box.append(open_owner())
            decryptor.decrypt_rtp = decrypt
            return decrypt(packet)

        decryptor.decrypt_rtp = during_decrypt
        receive(loud)
        queue = box[0]
    else:
        receive(loud)
        time.sleep(0.01)
        queue = open_owner()
    for seq in range(2, 8):
        receive(_wire(seq, OPUS_SILENCE_FRAME))
    deadline = time.monotonic() + 2
    while len(queue.pending) < 5 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert len(queue.pending) >= 5
    peaks = [np.abs(np.frombuffer(p.pcm, "<i2")).max() for p in queue.pending]
    assert max(peaks) == 0


def _peaks(decoder, packets):
    """Feed packets the way the router does and return each decoded peak."""
    peaks = {}
    for packet in packets:
        decoder.push_packet(packet)
        while decoder.router.waiter.is_ready():
            data = decoder.pop_data()
            pcm = np.abs(np.frombuffer(data.pcm, "<i2").astype(int))
            peaks[data.packet.sequence] = int(pcm.max())
    return peaks


@pytest.fixture
def opus_stream(monkeypatch, encoded_tone):
    """A real decoder for one speaker whose authorization begins at time 10."""
    install_dave_receive_adapter()
    made = []
    real = discord.opus.Decoder

    class Counted(real):
        def __init__(self):
            made.append(self)
            super().__init__()

    sink = VoiceIngress(ConsentRegistry("live.v1"), reader_epoch=1)
    sink.arrivals = dave_adapter.PacketArrivals(1, authorized_since=lambda _uid: 10.0)
    router = voice_recv_router.PacketRouter(sink, MagicMock())
    decoder = PacketDecoder(router, 99)
    decoder.set_user_id(7)
    monkeypatch.setattr(discord.opus, "Decoder", Counted)
    monkeypatch.setattr(sink, "_voice_client", MagicMock(), raising=False)

    def packet(seq, *, at, speech=False):
        made_packet = rtp(seq)
        made_packet.decrypted_data = encoded_tone if speech else OPUS_SILENCE_FRAME
        sink.arrivals.record(made_packet, 7, at)
        return made_packet

    return decoder, packet, made


def test_a_reordered_early_packet_leaves_no_trace_in_authorized_audio(opus_stream):
    """Packet 2 arrived before the click, but is decoded after packet 1."""
    decoder, packet, _made = opus_stream
    early = packet(2, at=9.0, speech=True)
    later = [packet(seq, at=11.0) for seq in (1, 3, 4, 5)]
    peaks = _peaks(decoder, [early, *later])
    assert peaks[2] > 1000  # Decoded, but the sink refuses it by its arrival.
    assert peaks[1] == peaks[3] == peaks[4] == 0


def test_next_packet_wakes_router_after_a_missed_signal(opus_stream, monkeypatch):
    decoder, packet, _made = opus_stream
    waiter = decoder.router.waiter
    decoder.push_packet(packet(1, at=11.0))
    signal = threading.Event()
    monkeypatch.setattr(waiter, "_ready", signal)
    clear = signal.clear

    def late_clear():
        signal.clear = clear
        decoder.push_packet(packet(2, at=11.0))  # After the empty check, before clear.
        clear()

    signal.clear = late_clear
    assert not waiter.wait(0)
    decoder.push_packet(packet(3, at=11.0))
    assert waiter.is_ready() and waiter.items == [decoder]


def test_router_schedules_a_backlog_once_and_waits_on_the_last_packet(opus_stream):
    decoder, packet, _made = opus_stream
    waiter = decoder.router.waiter
    for seq in (1, 2, 4, 5, 6):
        decoder.push_packet(packet(seq, at=11.0))
    for seq in (1, 2, 4, 5):
        assert waiter.items == [decoder]
        assert decoder.pop_data().packet.sequence == seq
    assert not waiter.is_ready() and not waiter.items


def test_packet_loss_does_not_reset_the_decoder(opus_stream):
    """A reset in the middle of speech is audible."""
    decoder, packet, made = opus_stream
    received = [packet(seq, at=11.0, speech=True) for seq in (1, 2, 4, 5, 6, 7)]
    peaks = _peaks(decoder, received)
    assert list(peaks) == [1, 2, 4, 5, 6]
    assert len(made) == 1


# ------------------------------------------------------- speaker map and teardown
def test_speaker_leaving_without_a_reader_is_forgotten(recv_client):
    """This raised inside discord.py's voice loop and ended it silently."""
    recv_client.map_speaker(7, 99)
    recv_client.unmap_speaker(7)
    assert recv_client.speakers() == {}


def test_reused_stream_id_survives_its_previous_speaker_leaving(recv_client):
    recv_client.listen(NullSink())
    router = recv_client.router()
    recv_client.map_speaker(3, 99)
    before = router.get_decoder(99)
    recv_client.map_speaker(1, 99)
    after = router.get_decoder(99)
    assert after is not before  # Person 3's buffered audio is not person 1's.

    recv_client.unmap_speaker(3)
    assert recv_client.speakers() == {99: 1}
    assert router.get_decoder(99) is after


def test_leaving_forgets_every_stream_id_of_that_person(recv_client):
    """Video events may announce audio id 0, and a rejoin brings a new id."""
    recv_client.map_speaker(7, 99)
    recv_client.map_speaker(7, 0)
    assert recv_client.speakers() == {99: 7}
    recv_client.map_speaker(7, 100)
    recv_client.map_speaker(8, 101)
    recv_client.unmap_speaker(7)
    assert recv_client.speakers() == {101: 8}


def test_long_run_of_rejected_packets_is_reported_once(caplog):
    install_dave_receive_adapter()
    buffer = HeapJitterBuffer()
    for seq in range(1, 6):
        buffer.push(RTPPacket(_wire(seq, b"x")))
        buffer.pop()
    with caplog.at_level("WARNING"):
        for seq in range(20_000, 20_600):
            assert not buffer.push(RTPPacket(_wire(seq, b"x")))
    assert len([r for r in caplog.records if "Rejected" in r.message]) == 1


@pytest.fixture
def orphan(monkeypatch):
    monkeypatch.setattr(dave_adapter, "RETIRE_TIMEOUT_S", 0.05)

    def build():
        state = MagicMock(loop=asyncio.get_running_loop())
        channel = MagicMock()
        channel.guild.change_voice_state = AsyncMock()
        client = OrphanClient(MagicMock(_connection=state), channel)
        client.stop.reset_mock()
        client.connection.state = ConnectionFlowState.connected
        client.connection.socket = MagicMock()
        client.connection.ws = MagicMock(close=AsyncMock())
        client.leave = channel.guild.change_voice_state
        client.unregister = state._remove_voice_client
        return client

    return build


@pytest.mark.asyncio
@pytest.mark.parametrize("successor", [False, True])
@pytest.mark.parametrize("failure", [None, RuntimeError, "hang"])
async def test_orphaned_client_stops_without_touching_a_successor(
    orphan, successor, failure
):
    """READY unregisters a running client; its own disconnect() would hang 30 s."""
    client = orphan()
    conn, ws = client.connection, client.connection.ws
    client.leave.side_effect = asyncio.Event().wait if failure == "hang" else failure

    await asyncio.wait_for(retire_voice_client(client, leave_channel=not successor), 1)
    assert not client.is_connected()
    client.stop.assert_called()
    ws.close.assert_awaited_once()  # Even if leaving the channel fails or hangs.
    conn.socket.close.assert_called_once()
    assert client.leave.await_count == int(not successor)
    client.unregister.assert_not_called()

    client.leave.reset_mock()
    await retire_voice_client(client, leave_channel=True)
    client.leave.assert_not_awaited()  # Already cleaned up, e.g. after a kick.


@pytest.mark.asyncio
async def test_retrying_client_never_rejoins_after_teardown(orphan):
    """The library's retry loop survives its own disconnect() and joins again."""
    client = orphan()
    conn = client.connection
    conn.state = ConnectionFlowState.disconnected
    unwound = []

    async def retry():
        try:
            await asyncio.sleep(60)
        finally:
            await asyncio.sleep(0)
            conn.state = ConnectionFlowState.got_both_voice_updates
            unwound.append(True)

    task = asyncio.create_task(retry())
    await asyncio.sleep(0)
    conn.poll_with(task)
    await asyncio.wait_for(retire_voice_client(client, leave_channel=True), 1)
    assert task.done() and unwound
    assert conn.state is ConnectionFlowState.disconnected
