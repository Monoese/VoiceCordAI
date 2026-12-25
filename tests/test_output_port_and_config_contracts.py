"""Frozen audio contracts and configuration parsing tests."""

from __future__ import annotations

import pytest

from src.audio.contracts import CaptureIdentity, OwnerVadChanged
from src.config.config import Config, parse_positive_int_env
from src.exceptions import ConfigurationError


def test_capture_identity_and_owner_vad_event():
    ident = CaptureIdentity(
        guild_session_id=1,
        voice_epoch=1,
        reader_epoch=1,
        user_id=42,
        consent_source="wake_word",
        grant_token=7,
        disclosure_epoch=1,
        captured_at=10.0,
        seq=1,
    )
    vad = OwnerVadChanged(identity=ident, speaking=True, observed_at=10.02)
    assert vad.identity.user_id == 42


def test_phase0_config_defaults_and_int_env_validation(monkeypatch):
    assert Config.LIVE_MODEL == "gpt-live-1.2"
    assert Config.LIVE_BACKEND_MODEL == "gpt-6-luna"
    assert Config.LIVE_STORE_SESSIONS is False
    assert Config.LIVE_WINDOW_IDLE_SECONDS == 30.0

    monkeypatch.setenv("TEST_POS_INT", "0")
    with pytest.raises(ConfigurationError):
        parse_positive_int_env("TEST_POS_INT", "10", max_value=100)
    monkeypatch.setenv("TEST_POS_INT", "101")
    with pytest.raises(ConfigurationError):
        parse_positive_int_env("TEST_POS_INT", "10", max_value=100)
    monkeypatch.setenv("TEST_POS_INT", "42")
    assert parse_positive_int_env("TEST_POS_INT", "10", max_value=100) == 42
