"""Regenerate the short question ping."""

from math import exp, pi, sin
from pathlib import Path
import struct
import wave

RATE = 48000


def sample(i: int) -> int:
    t = i / RATE
    envelope = min(1, t / 0.006, (0.24 - t) / 0.03) * exp(-13 * t)
    return round(6200 * envelope * sin(2 * pi * (780 + 420 * t) * t))


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "assets/audio_cues/task_ask.wav"
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        out.writeframes(
            b"".join(struct.pack("<h", sample(i)) for i in range(RATE * 24 // 100))
        )
