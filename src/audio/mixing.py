"""Mix the voices of a call into one mono stream without clipping."""

from collections.abc import Sequence

import numpy as np

_CEILING = 32000.0
_ATTACK = 48  # Samples (2-3 ms). Shorter would click; until then a peak is clipped.
_RELEASE = 0.02  # Per chunk, so the volume does not pump.


class VoiceMixer:
    """Sum s16le voices. Several loud ones are turned down together."""

    def __init__(self) -> None:
        self._gain = 1.0

    def mix(self, voices: Sequence[bytes], size: int) -> bytes:
        """`size` is the length of every voice and of the result, in bytes."""
        if len(voices) == 1 and self._gain == 1.0:
            return voices[0]
        if not voices:
            self._gain = 1.0
            return bytes(size)
        total = np.zeros(size // 2, dtype=np.float32)
        for voice in voices:
            total += np.frombuffer(voice, dtype="<i2")
        peak = float(np.abs(total).max())
        target = min(1.0, _CEILING / peak) if peak else 1.0
        if len(voices) == 1:
            target = 1.0  # One voice cannot clip.
        before, self._gain = self._gain, min(target, self._gain + _RELEASE)
        gain = np.full(len(total), self._gain, dtype=np.float32)
        ramp = min(_ATTACK, len(total))
        gain[:ramp] = np.linspace(before, self._gain, ramp, dtype=np.float32)
        return np.clip(np.rint(total * gain), -32768, 32767).astype("<i2").tobytes()
