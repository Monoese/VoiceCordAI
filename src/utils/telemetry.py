"""Lightweight monotonic latency instrumentation for voice turns and live windows."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class TurnLatencyTracker:
    """Records monotonic milestone timestamps for a single voice turn.

    Logs structured timing metadata only (no audio or transcript payloads).
    """

    guild_id: int
    turn_id: str
    provider: str
    started_at: float = field(default_factory=time.monotonic)
    milestones: dict[str, float] = field(default_factory=dict)

    def mark(self, name: str, at: float | None = None) -> float:
        ts = time.monotonic() if at is None else at
        self.milestones.setdefault(name, ts)
        return ts

    def elapsed_ms(self, start_name: str, end_name: str) -> float | None:
        start = self.milestones.get(start_name)
        end = self.milestones.get(end_name)
        if start is None or end is None:
            return None
        return round((end - start) * 1000.0, 1)

    def summary(self) -> dict[str, float]:
        pairs = (
            ("speech_end_to_first_wire_ms", "speech_end", "first_wire_byte"),
            ("first_wire_to_commit_ack_ms", "first_wire_byte", "commit_ack"),
            ("commit_ack_to_first_delta_ms", "commit_ack", "first_audio_delta"),
            ("first_delta_to_discord_read_ms", "first_audio_delta", "first_discord_read"),
            ("e2e_speech_end_to_first_delta_ms", "speech_end", "first_audio_delta"),
            ("e2e_speech_end_to_discord_read_ms", "speech_end", "first_discord_read"),
        )
        out: dict[str, float] = {}
        for label, a, b in pairs:
            val = self.elapsed_ms(a, b)
            if val is not None:
                out[label] = val
        return out

    def log_summary(self) -> None:
        metrics = self.summary()
        if not metrics:
            return
        formatted = " ".join(f"{k}={v:.1f}" for k, v in metrics.items())
        logger.info(
            "Turn latency guild=%s turn=%s provider=%s %s",
            self.guild_id,
            self.turn_id,
            self.provider,
            formatted,
        )
