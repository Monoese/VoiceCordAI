"""
Focused regression tests for the in-repo Discord DAVE inbound receive adapter.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import davey
import pytest
from discord.ext.voice_recv import router as voice_recv_router

from src.audio.dave_adapter import (
    EXPECTED_DAVE_PACKAGE_VERSIONS,
    OPUS_SILENCE_FRAME,
    decrypt_inbound_rtp_packet,
    install_dave_receive_adapter,
    strip_rtp_padding,
    verify_dave_receive_environment,
)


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
