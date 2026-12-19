"""
In-repo Discord DAVE (E2EE) inbound audio adapter for `discord-ext-voice-recv`.

Installs a narrow, idempotent wrapper around `PacketRouter.feed_rtp` so inbound
RTP payloads are validated for RFC 3550 padding and decrypted with the live
`discord.py` DAVE session immediately after transport decryption and before
routing / Opus decoding.
"""

from __future__ import annotations

import functools
import importlib.metadata
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import davey
from discord.ext.voice_recv import router as voice_recv_router

from src.utils.logger import get_logger

logger = get_logger(__name__)

EXPECTED_DAVE_PACKAGE_VERSIONS: dict[str, str] = {
    "discord.py": "2.7.1",
    "discord-ext-voice-recv": "0.5.2a179",
    "davey": "0.1.7",
}

OPUS_SILENCE_FRAME: bytes = b"\xf8\xff\xfe"
_WRAPPER_SENTINEL = "_vcai_dave_adapter_installed"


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

    def __init__(self, reader_epoch: int, capacity: int = 2048):
        self.reader_epoch = reader_epoch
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

    payload = strip_rtp_padding(
        bytes(raw_payload), bool(getattr(packet, "padding", False))
    )
    if payload is None:
        logger.debug("Dropping RTP packet with empty or malformed padding.")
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
            "Dropping RTP packet: DAVE decryption failed for user %s (ssrc=%s): %s",
            user_id,
            ssrc,
            exc,
        )
        return False

    if not decrypted:
        return False

    packet.decrypted_data = decrypted
    return True


def install_dave_receive_adapter() -> None:
    """Idempotently installs the narrow DAVE wrapper on `PacketRouter.feed_rtp`."""
    verify_dave_receive_environment()

    original_feed_rtp = voice_recv_router.PacketRouter.feed_rtp
    if getattr(original_feed_rtp, _WRAPPER_SENTINEL, False):
        return

    @functools.wraps(original_feed_rtp)
    def wrapped_feed_rtp(self: voice_recv_router.PacketRouter, packet: Any) -> None:
        arrival_at = time.monotonic()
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
    logger.info("Installed in-repo Discord DAVE inbound receive adapter.")
