"""
In-repo Discord DAVE (E2EE) inbound audio adapter for `discord-ext-voice-recv`.

Installs a narrow, idempotent wrapper around `PacketRouter.feed_rtp` so inbound
RTP payloads are validated for RFC 3550 padding and decrypted with the live
`discord.py` DAVE session immediately after transport decryption and before
routing / Opus decoding. It keeps the jitter buffer's one-packet lookahead even
when the next sequence number is missing.

It also corrects reader lifecycle bugs in the pinned library (an exiting router
stopped whichever reader was current, the UDP keepalive span whenever a send
failed, threads could miss `stop()`), keeps the speaker map consistent when
people leave or Discord reuses a stream id, and keeps audio from before an
authorization out of the first frames after it.
"""

from __future__ import annotations

import asyncio
import functools
import importlib.metadata
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import davey
import discord
from discord.ext.voice_recv import VoiceRecvClient
from discord.ext.voice_recv import buffer as voice_recv_buffer
from discord.ext.voice_recv import opus as voice_recv_opus
from discord.ext.voice_recv import reader as voice_recv_reader
from discord.ext.voice_recv import router as voice_recv_router
from discord.ext.voice_recv import rtp as voice_recv_rtp
from discord.utils import MISSING
from discord.voice_state import ConnectionFlowState

from src.utils.logger import get_logger

logger = get_logger(__name__)

EXPECTED_DAVE_PACKAGE_VERSIONS: dict[str, str] = {
    "discord.py": "2.7.1",
    "discord-ext-voice-recv": "0.5.2a179",
    "davey": "0.1.7",
}

OPUS_SILENCE_FRAME: bytes = b"\xf8\xff\xfe"
_WRAPPER_SENTINEL = "_vcai_dave_adapter_installed"
_FENCE_ATTR = "_vcai_authorized_since"
KEEPALIVE_RETRY_S = 5.0
STOP_POLL_S = 1.0
RETIRE_TIMEOUT_S = 5.0
REJECTED_ATTR = "_vcai_rejected_packets"
REJECTED_WARN_PACKETS = 250  # About five seconds of speech.
_receipt = threading.local()


@dataclass(frozen=True, slots=True)
class PacketArrival:
    arrival_at: float
    reader_epoch: int
    user_id: int


class PacketArrivals:
    """One reader's bounded handoff from the socket to the decoded PCM path.

    Keep the original slotted packet too. A duplicate RTP key or synthetic
    FEC packet must never inherit another packet's arrival or attribution.
    """

    def __init__(
        self,
        reader_epoch: int,
        capacity: int = 2048,
        *,
        authorized_since: Callable[[int], float | None] | None = None,
    ):
        """`authorized_since(user_id)` is when that user's current capture began."""
        self.reader_epoch = reader_epoch
        self._authorized_since = authorized_since
        self._capacity = capacity
        self._entries: OrderedDict[tuple[int, int, int], tuple[Any, PacketArrival]] = (
            OrderedDict()
        )
        self._lock = threading.Lock()
        self._closed = False

    def record(self, packet: Any, user_id: int, arrival_at: float) -> None:
        key = (packet.ssrc, packet.sequence, packet.timestamp)
        arrival = PacketArrival(arrival_at, self.reader_epoch, user_id)
        with self._lock:
            if self._closed:
                return
            self._entries[key] = packet, arrival
            self._entries.move_to_end(key)
            if len(self._entries) > self._capacity:
                self._entries.popitem(last=False)

    def take(self, packet: Any) -> PacketArrival | None:
        key = (packet.ssrc, packet.sequence, packet.timestamp)
        with self._lock:
            entry = self._entries.get(key)
            if entry is None or entry[0] is not packet:
                return None
            del self._entries[key]
            return entry[1]

    def authorization_started(self, packet: Any) -> float | None:
        """When the authorization covering `packet` began; None if none does."""
        if self._authorized_since is None:
            return None
        with self._lock:
            entry = self._entries.get((packet.ssrc, packet.sequence, packet.timestamp))
        if entry is None or entry[0] is not packet:
            return None
        since = self._authorized_since(entry[1].user_id)
        return since if since is not None and entry[1].arrival_at >= since else None

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._entries.clear()


def verify_dave_receive_environment() -> None:
    """Enforces exact pinned package versions required by this DAVE adapter.

    Raises:
        RuntimeError: If any pinned package is missing or does not match the
            verified version compatible with this adapter.
    """
    mismatches: list[str] = []
    for dist_name, expected_version in EXPECTED_DAVE_PACKAGE_VERSIONS.items():
        try:
            installed_version = importlib.metadata.version(dist_name)
        except importlib.metadata.PackageNotFoundError:
            mismatches.append(
                f"{dist_name}: not installed (expected {expected_version})"
            )
            continue
        if installed_version != expected_version:
            mismatches.append(
                f"{dist_name}=={installed_version} (expected =={expected_version})"
            )

    if mismatches:
        raise RuntimeError(
            "Incompatible Discord voice/DAVE package versions for in-repo DAVE adapter: "
            + ", ".join(mismatches)
        )


def strip_rtp_padding(payload: bytes, has_padding: bool) -> bytes | None:
    """Validates and strips RFC 3550 RTP padding from a transport-decrypted payload.

    Returns:
        The unpadded payload bytes, or `None` if the payload is empty or padding
        is malformed (zero length or exceeds payload length).
    """
    if not payload:
        return None
    if not has_padding:
        return payload

    pad_len = payload[-1]
    if pad_len == 0 or pad_len > len(payload):
        return None

    stripped = payload[:-pad_len]
    return stripped if stripped else None


def decrypt_inbound_rtp_packet(packet: Any, voice_client: Any) -> bool:
    """Validates padding and applies live DAVE decryption to `packet.decrypted_data`.

    Uses only `voice_client._connection`'s live DAVE protocol state/session and
    `voice_client._ssrc_to_id`. Never passes ciphertext or malformed payloads
    through to Opus.

    Returns:
        True if `packet` is safe to route to Opus decoding, False to drop it.
    """
    raw_payload = getattr(packet, "decrypted_data", None)
    if not isinstance(raw_payload, (bytes, bytearray)):
        return False

    has_padding = bool(getattr(packet, "padding", False))
    payload = strip_rtp_padding(bytes(raw_payload), has_padding)
    if payload is None:
        # Discord sends padding-only packets all the time to probe bandwidth.
        if not (has_padding and raw_payload and raw_payload[-1] == len(raw_payload)):
            logger.debug("Dropping empty RTP packet or one with malformed padding.")
        return False

    packet.decrypted_data = payload
    if getattr(packet, "padding", False):
        packet.padding = False

    # Per DAVE spec, 3-byte Opus silence frames are sent unencrypted.
    if payload == OPUS_SILENCE_FRAME:
        return True

    conn = getattr(voice_client, "_connection", None)
    if conn is None:
        logger.debug(
            "Dropping RTP packet: voice client has no active connection state."
        )
        return False

    protocol_version = getattr(conn, "dave_protocol_version", None)
    if not isinstance(protocol_version, int) or protocol_version < 0:
        logger.debug(
            "Dropping RTP packet: invalid DAVE protocol version %r.", protocol_version
        )
        return False

    # Protocol version 0 indicates unencrypted voice transport (no DAVE active).
    if protocol_version == 0:
        return True

    dave_session = getattr(conn, "dave_session", None)
    if dave_session is None or not getattr(dave_session, "ready", False):
        logger.debug(
            "Dropping RTP packet: DAVE protocol %s negotiated but session is %s.",
            protocol_version,
            "missing" if dave_session is None else "not ready",
        )
        return False

    ssrc_to_id = getattr(voice_client, "_ssrc_to_id", None)
    ssrc = getattr(packet, "ssrc", None)
    user_id = ssrc_to_id.get(ssrc) if isinstance(ssrc_to_id, dict) else None
    if user_id is None:
        logger.debug("Dropping DAVE RTP packet for unknown speaker SSRC %r.", ssrc)
        return False

    try:
        decrypted = dave_session.decrypt(user_id, davey.MediaType.audio, payload)
    except Exception as exc:  # noqa: BLE001
        logger.debug(
            "Dropping RTP packet: DAVE decryption failed for user %s (ssrc=%s, %s).",
            user_id,
            ssrc,
            type(exc).__name__,
        )
        return False

    if not decrypted:
        return False

    packet.decrypted_data = decrypted
    return True


class _BoundedEvent(threading.Event):
    """An event whose unbounded wait still wakes up to re-check a stop flag.

    The library signals `stop()` with a set-then-clear pulse that a thread can
    miss, which left it, its reader and its sink alive forever.
    """

    def wait(self, timeout: float | None = None) -> bool:
        return super().wait(STOP_POLL_S if timeout is None else timeout)


def _forget_reader(client: Any, reader: Any) -> None:
    if client._reader is reader:
        client._reader = MISSING


def _stop_failed_reader(reader: Any, exc: Exception) -> None:
    """Stop only `reader`; its client drops it on the loop, where readers change."""
    logger.error("Voice reader thread failed (%s).", type(exc).__name__)
    reader.error = exc
    reader.stop()
    try:
        reader.voice_client.client.loop.call_soon_threadsafe(
            _forget_reader, reader.voice_client, reader
        )
    except RuntimeError:
        pass  # Loop closed during shutdown.


def _run_router(self: voice_recv_router.PacketRouter) -> None:
    """`PacketRouter.run` that stops only the reader it belongs to.

    The library calls `voice_client.stop_listening()` on every exit. After a
    quick stop-then-listen that hits the successor while it is starting: the
    client forgets a reader that keeps running and can never be stopped. It then
    decrypts every packet first, and DAVE rejects the second decryption, so all
    later readers go deaf.
    """
    try:
        _route_packets(self)
    except Exception as exc:  # noqa: BLE001
        _stop_failed_reader(self.reader, exc)
    finally:
        self.waiter.clear()


def _route_packets(self: voice_recv_router.PacketRouter) -> None:
    """Stop can wake a waiting router or race an in-flight decode."""
    while not self._end_thread.is_set():
        self.waiter.wait()
        with self._lock:
            for decoder in self.waiter.items:
                if self._end_thread.is_set():
                    return
                data = decoder.pop_data()
                if data is not None and not self._end_thread.is_set():
                    self.sink.write(data.source, data)


def _run_event_router(self: voice_recv_router.SinkEventRouter) -> None:
    """`SinkEventRouter.run` with the same owner-only stop."""
    try:
        self._do_run()
    except Exception as exc:  # noqa: BLE001
        _stop_failed_reader(self.reader, exc)


def _run_keepalive(self: voice_recv_reader.UDPKeepAlive) -> None:
    """`UDPKeepAlive.run` that waits after a failed send and exits on `stop()`.

    macOS always refuses `sendto` on Discord's connected UDP socket, so the
    library's immediate retry kept one CPU core busy per reader.
    """
    while not self._end_thread.is_set():
        delay = KEEPALIVE_RETRY_S
        if self.voice_client.is_connected():
            conn = self.voice_client._connection
            try:
                conn.socket.sendto(
                    self.counter.to_bytes(8, "big"),
                    (conn.endpoint_ip, conn.voice_port),
                )
            except Exception:  # noqa: BLE001
                pass
            else:
                self.counter += 1
                delay = self.delay
        self._end_thread.wait(delay)


def _wrap_reader_start(original: Any) -> Any:
    @functools.wraps(original)
    def start(self: voice_recv_reader.AudioReader) -> None:
        self.speaking_timer.speaking_timer_event = _BoundedEvent()
        self.packet_router.waiter._ready = _BoundedEvent()
        try:
            original(self)
        except BaseException:
            self.active = True  # `stop()` ignores a half-started reader otherwise.
            self.stop()
            raise
        if self.error is not None:
            self.stop()  # A thread failed before `active` was set.

    return start


def _wrap_reader_callback(original: Any) -> Any:
    @functools.wraps(original)
    def callback(self: voice_recv_reader.AudioReader, packet_data: bytes) -> None:
        _receipt.at = time.monotonic()  # Before decryption can delay the packet.
        try:
            original(self, packet_data)
        finally:
            _receipt.at = None

    return callback


def _wrap_decode_packet(original: Any) -> Any:
    """Never let an authorized packet follow an unauthorized one in the same decoder.

    Opus carries state between frames, so unauthorized speech would otherwise
    remain audible in the next authorized frame. Reordering can put it there even
    after the authorization began.
    """

    @functools.wraps(original)
    def decode_packet(self: voice_recv_opus.PacketDecoder, packet: Any) -> Any:
        arrivals = getattr(self.sink, "arrivals", None)
        if isinstance(arrivals, PacketArrivals):
            since = arrivals.authorization_started(packet)
            if since is not None and since != getattr(self, _FENCE_ATTR, None):
                self._decoder = discord.opus.Decoder()
            setattr(self, _FENCE_ATTR, since)
        return original(self, packet)

    return decode_packet


def _forget_stream(client: VoiceRecvClient, ssrc: int) -> None:
    del client._ssrc_to_id[ssrc]
    if reader := client._reader:
        reader.speaking_timer.drop_ssrc(ssrc)
        reader.packet_router.destroy_decoder(ssrc)


def _add_ssrc(self: VoiceRecvClient, user_id: int, ssrc: int) -> None:
    """`VoiceRecvClient._add_ssrc` that also clears a stream id's previous speaker.

    Otherwise that person leaving later would silence its new speaker, and audio
    still buffered from them would be attributed to the new one.
    """
    if not ssrc:
        return  # Video events announce 0 for somebody without audio.
    previous = self._ssrc_to_id.get(ssrc)
    if previous is not None and previous != user_id:
        if self._id_to_ssrc.get(previous) == ssrc:
            del self._id_to_ssrc[previous]
        _forget_stream(self, ssrc)
    self._ssrc_to_id[ssrc] = user_id
    self._id_to_ssrc[user_id] = ssrc
    if reader := self._reader:
        reader.packet_router.set_user_id(ssrc, user_id)  # Accepts the id again.


def _remove_ssrc(self: VoiceRecvClient, *, user_id: int) -> None:
    """`VoiceRecvClient._remove_ssrc` that works while no reader is attached.

    The library assumed one, so somebody leaving while the bot was connecting or
    switching providers raised inside discord.py's voice loop and ended it. It
    also kept earlier stream ids of the same person.
    """
    self._id_to_ssrc.pop(user_id, None)
    for ssrc in [s for s, uid in self._ssrc_to_id.items() if uid == user_id]:
        _forget_stream(self, ssrc)


def _rtp_before(
    self: voice_recv_rtp.RTPPacket, other: voice_recv_rtp._PacketCmpMixin
) -> bool:
    """Order the heap across 65535 → 0, including arrivals in reverse order.

    The pinned comparison requires both sequence and timestamp to be smaller,
    but they wrap independently. The heap's 10,000-packet acceptance window
    fits within half a sequence cycle.
    """
    if self.ssrc != other.ssrc:
        raise TypeError("Cannot compare packets from different streams")
    return 0 < (other.sequence - self.sequence) % 65536 < 32768


def _update_has_item(self: voice_recv_buffer.HeapJitterBuffer) -> None:
    """After prefill, let pop take exactly what peek offers, even after a gap.

    Otherwise the router schedules a zero-timeout pop that fails. The decoder
    then flushes the heap, discarding every packet after the first.
    """
    if self._prefill == 0 and self.peek() is not None:
        self._has_item.set()
    else:
        self._has_item.clear()


def _flag_ready_state(self: voice_recv_opus.PacketDecoder) -> None:
    """Schedule a ready decoder once, not once per packet in a burst.

    The waiter is a list. Duplicate entries keep calling pop after the buffer
    is no longer ready, consuming even the lookahead packet.
    """
    waiter = self.router.waiter
    waiter.unregister(self)
    if self._buffer._has_item.is_set():
        # Signal again: wait() can clear the previous signal as it goes to sleep.
        waiter.register(self)


def _wrap_buffer_push(original: Any) -> Any:
    """Report a speaker whose packets are all rejected as old.

    The jitter buffer does that after a jump of over 10,000 packet numbers, and
    can keep doing it for minutes. It has not been seen in practice yet.
    """

    @functools.wraps(original)
    def push(self: voice_recv_buffer.HeapJitterBuffer, packet: Any) -> bool:
        if original(self, packet):
            setattr(self, REJECTED_ATTR, 0)
            return True
        rejected = getattr(self, REJECTED_ATTR, 0) + 1
        setattr(self, REJECTED_ATTR, rejected)
        if rejected == REJECTED_WARN_PACKETS:
            logger.warning(
                "Rejected %d consecutive voice packets as old (ssrc=%s); "
                "this speaker is not being heard.",
                rejected,
                packet.ssrc,
            )
        return False

    return push


async def retire_voice_client(client: Any, *, leave_channel: bool) -> None:
    """Stop a client that is not simply connected, in bounded time.

    It may be retrying, kicked, or no longer registered with discord.py. The
    caller unregisters it. Pass `leave_channel=False` when a newer client owns
    the guild's voice state.
    """
    client.stop()
    conn = client._connection
    conn._socket_reader.stop()  # Its thread otherwise outlives a plain close.
    running = [t for t in (conn._connector, conn._runner) if t and not t.done()]
    if not running and conn.state is ConnectionFlowState.disconnected:
        return  # Already cleaned up, e.g. after a kick.
    for task in running:
        task.cancel()
    if running:
        # They write the connection state while unwinding, so let them finish.
        await asyncio.wait(running, timeout=RETIRE_TIMEOUT_S)
    conn._connector = conn._runner = None
    conn.state = ConnectionFlowState.disconnected
    conn._expecting_disconnect = True  # Our own leave event needs no reaction.
    closing = []
    if conn.ws:
        closing.append(conn.ws.close())  # Also stops its heartbeat thread.
    if leave_channel and client.channel is not None:
        closing.append(client.channel.guild.change_voice_state(channel=None))
    try:
        async with asyncio.timeout(RETIRE_TIMEOUT_S):
            await asyncio.gather(*closing, return_exceptions=True)
    except TimeoutError:
        logger.warning("Timed out closing a voice client.")
    finally:
        conn._connected.set()  # Release threads waiting for a connection.
        conn._connected.clear()
        if conn.socket:
            conn.socket.close()


def install_dave_receive_adapter() -> None:
    """Idempotently installs the DAVE wrapper and the reader lifecycle fixes."""
    verify_dave_receive_environment()

    original_feed_rtp = voice_recv_router.PacketRouter.feed_rtp
    if getattr(original_feed_rtp, _WRAPPER_SENTINEL, False):
        return

    @functools.wraps(original_feed_rtp)
    def wrapped_feed_rtp(self: voice_recv_router.PacketRouter, packet: Any) -> None:
        arrival_at = getattr(_receipt, "at", None) or time.monotonic()
        reader = getattr(self, "reader", None)
        voice_client = getattr(reader, "voice_client", None)
        arrivals = getattr(getattr(self, "sink", None), "arrivals", None)
        mapping = getattr(voice_client, "_ssrc_to_id", None)
        user_id = mapping.get(packet.ssrc) if isinstance(mapping, dict) else None
        if not decrypt_inbound_rtp_packet(packet, voice_client):
            return
        if (
            isinstance(arrivals, PacketArrivals)
            and isinstance(user_id, int)
            and voice_client is not None
            and mapping is not None
            and mapping is voice_client._ssrc_to_id
            and mapping.get(packet.ssrc) == user_id
        ):
            arrivals.record(packet, user_id, arrival_at)
        original_feed_rtp(self, packet)

    setattr(wrapped_feed_rtp, _WRAPPER_SENTINEL, True)
    voice_recv_router.PacketRouter.feed_rtp = wrapped_feed_rtp
    voice_recv_router.PacketRouter.run = _run_router
    voice_recv_router.SinkEventRouter.run = _run_event_router
    voice_recv_reader.UDPKeepAlive.run = _run_keepalive
    reader_cls = voice_recv_reader.AudioReader
    if not hasattr(reader_cls.start, "__wrapped__"):
        reader_cls.start = _wrap_reader_start(reader_cls.start)
        reader_cls.callback = _wrap_reader_callback(reader_cls.callback)
        decoder_cls = voice_recv_opus.PacketDecoder
        decoder_cls._decode_packet = _wrap_decode_packet(decoder_cls._decode_packet)
        decoder_cls._flag_ready_state = _flag_ready_state
        voice_recv_rtp.RTPPacket.__lt__ = _rtp_before
        buffer_cls = voice_recv_buffer.HeapJitterBuffer
        buffer_cls._update_has_item = _update_has_item
        buffer_cls.push = _wrap_buffer_push(buffer_cls.push)
    VoiceRecvClient._add_ssrc = _add_ssrc
    VoiceRecvClient._remove_ssrc = _remove_ssrc
    logger.info("Installed in-repo Discord DAVE inbound receive adapter.")
