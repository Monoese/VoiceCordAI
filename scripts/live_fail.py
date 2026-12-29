"""Regenerate the local failure cue: two short, low buzzer pulses."""

from math import pi, sin
from pathlib import Path
import struct
import wave

RATE = 48000


def sample(i: int) -> int:
    t = i / RATE % 0.15
    if t >= 0.11:
        return 0
    envelope = min(1, t / 0.01, (0.11 - t) / 0.02)
    phase = 2 * pi * 185 * t
    return round(4500 * envelope * (sin(phase) + 0.35 * sin(3 * phase)))


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "assets/audio_cues/live_fail.wav"
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        out.writeframes(
            b"".join(struct.pack("<h", sample(i)) for i in range(RATE * 3 // 10))
        )
