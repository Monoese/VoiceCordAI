"""How much of an answer the listeners have heard.

Vendors send an answer faster than it plays and give no word timings. History
must not claim more than was heard, yet an interrupted answer stays part of the
conversation. So its text is reported while it plays, in proportion to the audio.
"""

import re
from dataclasses import dataclass

from src.audio.contracts import OutputPort, PlaybackStreamHandle

BYTES_PER_MS = 48  # 24 kHz mono PCM16, what every provider sends.
TRANSCRIPT_WAIT_S = 2.0  # How long an answer waits for the question's transcript.
PLAYBACK_TICK_S = 0.25


@dataclass(slots=True, repr=False, kw_only=True)
class HeardReply:
    text: str = ""
    handle: PlaybackStreamHandle | None = None
    audio_bytes: int = 0
    reported: int = 0  # Characters.
    done: bool = False
    deadline: float = 0

    def heard(self, played_ms: int | None) -> bool:
        """True once all of the audio was played."""
        return bool(
            self.audio_bytes
            and played_ms
            and played_ms >= self.audio_bytes // BYTES_PER_MS
        )

    def take_played(self, played_ms: int | None) -> str:
        """The text played since the last call, up to a word boundary."""
        if not self.text or not self.audio_bytes or not played_ms:
            return ""
        end = len(self.text)
        if not self.heard(played_ms):
            end = end * played_ms * BYTES_PER_MS // self.audio_bytes
            if re.search(r"\s", self.text.strip()):
                while end > self.reported and not self.text[end].isspace():
                    end -= 1
        if end <= self.reported:
            return ""
        delta, self.reported = self.text[self.reported : end], end
        return delta

    def advance(self, output: OutputPort) -> tuple[str, bool]:
        """The text played since the last call, and whether more is to come."""
        if self.handle is None:
            return "", False
        stream_id = self.handle.stream_id
        played = output.get_played_ms(stream_id)
        playing = (
            not self.heard(played)
            and not output.stream_overflowed(stream_id)
            and output.snapshot().active_handle == self.handle
        )
        return self.take_played(played), playing
