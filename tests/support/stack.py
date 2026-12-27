"""The whole bot except Discord and the vendor, for every model.

Discord voice packets go in, the real wake pool, pump, session and adapter talk
to a loopback server, and a stand-in for discord.py's player hears what comes out.
"""

import asyncio
import base64
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np

from src.audio import wakeword
from src.bot.session.guild_session import GuildSession
from src.bot.session.live_policy import LiveWindowState
from src.config.config import Config
from tests.ai_services.fake_gemini_live_server import FakeGeminiLiveServer
from tests.ai_services.fake_live_server import FakeLiveWSServer
from tests.ai_services.fake_openai_realtime_server import RealtimeServer
from tests.support.ingress import rtp
from tests.support.providers import (
    gemini_live_settings,
    gemini_settings,
    openai_live_settings,
    openai_realtime_settings,
    spec,
)
from tests.support.sessions import Click, make_guild_and_channel, wait_until

USER = 42


def _voice() -> list[bytes]:
    """A buzz that WebRTC VAD takes for speech, as Discord frames."""
    t = np.arange(48000 // 5) / 48000
    wave = sum(np.sin(2 * np.pi * 140 * k * t) / k for k in range(1, 25))
    mono = (wave / np.abs(wave).max() * 12000).astype("<i2")
    return [np.repeat(part, 2).tobytes() for part in np.split(mono, 10)]


VOICE = _voice()
QUIET = bytes(3840)


def reply(seconds: float) -> str:
    """An answer as both vendors send it: 24 kHz mono PCM in base64."""
    pcm = np.full(int(24000 * seconds), 6000, dtype="<i2").tobytes()
    return base64.b64encode(pcm).decode()


def receive(session, member, seq, data, slot=None):
    """One 20 ms packet of this member arrives from Discord."""
    ingress = session.live.ingress
    if ingress is None:
        return
    packet = rtp(seq, None if slot is None else slot * 960, ssrc=member.id)
    ingress.arrivals.record(packet, member.id, asyncio.get_running_loop().time())
    ingress.write(member, SimpleNamespace(packet=packet, pcm=data))


class HearsTheVoice:
    """A wake model that takes any loud window for the wake word."""

    def __init__(self, _path):
        pass

    def score(self, samples):
        return float(np.abs(samples).max() > 3000)

    def reset(self):
        pass


class OpenAILive:
    name, manual = "openai-live", False
    Server = FakeLiveWSServer

    def __init__(self, server):
        self.server = server

    def settings(self):
        return openai_live_settings(
            websocket_base_url=self.server.base_url,
            websocket_connection_options={"proxy": None, "close_timeout": 1},
        )

    @property
    def calls(self):
        return len(self.server.connections)

    @property
    def audio(self):
        """The audio the vendor has received, in base64."""
        kind = "session.input_audio.append"
        return [f["audio"] for f in self.server.frames if f["type"] == kind]

    @property
    def heard(self):
        return sum(map(len, self.audio))

    @property
    def sounds(self):
        """How much of that is more than silence, which is all "A" in base64."""
        return sum(bool(data.strip("A=")) for data in self.audio)

    @property
    def ended(self):
        """Calls the vendor was told to end, so that it stops charging."""
        return sum(f["type"] == "session.close" for f in self.server.frames)

    @property
    def told(self):
        """What the newest call was told about earlier ones."""
        start = [f for f in self.server.frames if f["type"] == "session.start"][-1]
        return str(start["session"].get("input", ""))

    async def answer(self, question, text, *, manual, seconds=0.4):
        for source, words in (("input", question), ("output", text)):
            kind = f"session.{source}_transcript.delta"
            await self.server.send({"type": kind, "delta": words})
        data = reply(seconds)
        await self.server.send({"type": "session.output_audio.delta", "delta": data})

    async def request_text(self, manual, **fields):
        await self.server.parallel_tools("show_text", [fields])

    @property
    def outputs(self):
        return [
            f["item"]["output"]
            for f in self.server.frames
            if f.get("item", {}).get("type") == "function_call_output"
        ]

    async def after_text(self):
        await wait_until(
            lambda: any(f["type"] == "response.create" for f in self.server.frames)
        )
        await self.server.send(
            {
                "type": "response.event",
                "delegation_id": "d",
                "event": {
                    "type": "response.completed",
                    "response": {"id": "next", "output": []},
                },
            }
        )
        await self.answer("the steps?", "They're in chat.", manual=False)

    async def finish(self):
        """The answer is complete."""

    async def interrupted(self):
        """This model says nothing: we stop playback when the owner speaks."""
        raise NotImplementedError

    async def drop(self):
        self.server.drop()


class OpenAIRealtime(OpenAILive):
    name, manual = "openai", True

    class Server(RealtimeServer):
        opened = ended = 0

        async def _handle(self, conn):
            self.opened += 1
            await super()._handle(conn)
            self.ended += 1

    turn = asked = 0

    async def _sent(self, kind):
        """The adapter sends `kind` once for every press."""
        await wait_until(lambda: self.server.types.count(kind) == self.asked)

    def settings(self):
        return openai_realtime_settings(websocket_base_url=self.server.url)

    @property
    def calls(self):
        return self.server.opened

    @property
    def ended(self):
        return self.server.ended

    @property
    def audio(self):
        kind = "input_audio_buffer.append"
        return [f["audio"] for f in self.server.frames if f["type"] == kind]

    @property
    def told(self):
        last = max(
            n for n, kind in enumerate(self.server.types) if kind == "session.update"
        )
        items = [
            f["item"]
            for f in self.server.frames[last:]
            if f["type"] == "conversation.item.create"
        ]
        return str(items or "")

    async def answer(self, question, text, *, manual, seconds=0.4):
        key = await self.begin(question, manual)
        await self.server.assistant(key, text=text)
        await self.server.audio(base64.b64decode(reply(seconds)), key)

    async def begin(self, question, manual):
        self.turn += 1
        key = str(self.turn)
        if manual:
            self.asked += 1
            await self._sent("input_audio_buffer.commit")
        else:
            await self.server.speech(key)
        await self.server.committed(key)
        if manual:
            await self._sent("response.create")
        await self.server.user(key, text=question)
        await self.server.created(key)
        return key

    async def request_text(self, manual, **fields):
        key = await self.begin("the steps?", manual)
        await self.server.done(
            key,
            output=[
                {
                    "type": "function_call",
                    "name": "show_text",
                    "call_id": "display",
                    "arguments": json.dumps(fields),
                }
            ],
        )

    async def after_text(self):
        def followup():
            return next(
                (
                    f["response"]["metadata"]
                    for f in self.server.frames
                    if f["type"] == "response.create"
                    and "metadata" in f.get("response", {})
                ),
                None,
            )

        await wait_until(followup)
        metadata = followup()
        self.turn += 1
        key = str(self.turn)
        await self.server.created(key, metadata=metadata)
        await self.server.assistant(key, text="They're in chat.")
        await self.server.audio(base64.b64decode(reply(0.4)), key)

    async def finish(self):
        await self.server.done(str(self.turn))

    async def interrupted(self):
        await self.server.speech(str(self.turn + 1))

    async def drop(self):
        self.server.conn.transport.abort()


class GeminiLive(OpenAILive):
    name = "gemini-live"
    Server = FakeGeminiLiveServer
    turn = 0

    def settings(self):
        return gemini_live_settings(base_url=self.server.base_url)

    @property
    def calls(self):
        return len(self.server.connections)

    @property
    def audio(self):
        return [f["data"] for f in self.server.of_type("input.audio.append")]

    @property
    def ended(self):
        over_http = len(set(self.server.cancels))
        return over_http + sum(
            len(self.server.of_type("interaction." + kind))
            for kind in ("complete", "cancel")
        )

    @property
    def told(self):
        return str(self.server.creates[-1].get("input") or "")

    async def request_text(self, manual, **fields):
        if manual:
            await self.server.wait_for("input.audio.activity_end")
        if self.manual:
            await self._status("in_progress")
        await self.server.send(
            {
                "event_type": "function_call",
                "call_id": "display",
                "name": "show_text",
                "arguments": fields,
            }
        )
        if self.manual:
            await self._status("requires_action")

    @property
    def outputs(self):
        return [f["result"] for f in self.server.of_type("function_result")]

    async def after_text(self):
        await self.answer("the steps?", "They're in chat.", manual=False)

    async def _status(self, value):
        await self.server.send(
            {
                "event_type": "interaction.status_update",
                "interaction_id": f"int_{self.calls}",
                "status": value,
            }
        )

    async def answer(self, question, text, *, manual, seconds=0.4):
        self.turn += 1
        if self.manual:
            if manual:
                await self.server.wait_for("input.audio.activity_end")
            await self._status("in_progress")
        kind = "output.transcript."
        for source, words in (("user", question), ("model", text)):
            tid = {"transcript_id": f"{source}{self.turn}"}
            await self.server.send(
                {"event_type": kind + "start", "source": source} | tid
            )
            await self.server.send(
                {
                    "event_type": kind + "delta",
                    "text": words,
                    "transcription_type": "final",
                }
                | tid
            )
            await self.server.send({"event_type": kind + "stop"} | tid)
        stream = {"stream_id": f"s{self.turn}"}
        await self.server.send({"event_type": "output.audio.start"} | stream)
        data = reply(seconds)
        await self.server.send(
            {"event_type": "output.audio.append", "data": data} | stream
        )

    async def finish(self):
        stream = {"stream_id": f"s{self.turn}"}
        await self.server.send({"event_type": "output.audio.stop"} | stream)
        if self.manual:
            await self._status("idle")

    async def interrupted(self):
        await self.server.send(
            {"event_type": "output.interrupted", "stream_id": f"s{self.turn}"}
        )

    async def drop(self):
        await self.server.drop()


class Gemini(GeminiLive):
    name, manual = "gemini", True

    def settings(self):
        return gemini_settings(base_url=self.server.base_url)


MODELS = (OpenAILive, GeminiLive, OpenAIRealtime, Gemini)


class Stack:
    def __init__(self, model, trigger):
        self.model, self.trigger = model, trigger
        self.manual = model.manual and trigger == "press"
        self.shared = not model.manual  # One call for everybody, with buttons.
        self.guild, self.voice, self.text, self.member, self.vc = (
            make_guild_and_channel(user_id=USER)
        )
        self.seq = 0
        self.paused, self.spoke_at = 0, None
        self.pace = 0.002  # Ten times faster than real time.
        self.played = 0  # Frames of an answer that the channel has heard.
        self.notices = []
        self.ctx = SimpleNamespace(
            guild=self.guild,
            channel=self.text,
            author=self.member,
            send=AsyncMock(),
            defer=AsyncMock(),
        )
        bot = MagicMock()
        bot.user = SimpleNamespace(id=9999)
        settings = model.settings()
        self.session = GuildSession(
            self.guild,
            bot,
            {model.name: spec(model.name, settings=settings)},
        )
        connection = self.session.voice_connection
        connection.connect_to_channel = AsyncMock(return_value=True)
        connection.current_channel = lambda: self.voice
        connection.disconnect = AsyncMock()
        connection._owned_client = self.vc
        notices = self.session.notices
        notices.spawn_notice = lambda text, **_: self.notices.append(text)

    @property
    def runtime(self):
        return self.session.live.runtime

    @property
    def active(self):
        if self.shared and not any(p.connected for p in self.runtime.status.people):
            return False
        return self.runtime.state is LiveWindowState.ACTIVE

    async def click(self, label):
        click = Click(self.member)
        await click.press(self.session.ui_manager.standby_message, label)
        return click

    @property
    def standby(self):
        return self.runtime.state is LiveWindowState.STANDBY

    async def player(self):
        """Discord's player: one 20 ms frame after the other."""
        while True:
            await asyncio.sleep(self.pace)
            if self.vc.source is not None and self.vc.is_playing():
                if np.frombuffer(self.vc.source.read(), "<i2").any():
                    self.played += 1

    async def frames(self, *frames):
        now = asyncio.get_running_loop().time
        if self.spoke_at is not None:
            # Discord's timestamps move on in a pause, its sequence numbers don't.
            self.paused += int((now() - self.spoke_at) / 0.02)
        for data in frames:
            self.seq += 1
            slot = self.seq + self.paused
            receive(self.session, self.member, self.seq, data, slot)
            await asyncio.sleep(self.pace)
        self.spoke_at = now()

    async def speak(self):
        """Say something, and wait until the vendor has some of it."""
        before = self.model.sounds
        await self.frames(*VOICE)
        await wait_until(lambda: self.model.sounds > before)

    @asynccontextmanager
    async def talking(self):
        async def talk():
            while True:
                await self.frames(*VOICE)

        task = asyncio.create_task(talk())
        try:
            yield
        finally:
            task.cancel()

    async def opt_in(self):
        if self.trigger == "wake":
            await self.session.handle_consent_reaction(USER, True, self.member)
            pool = self.session.live.wake_pool
            await wait_until(lambda: pool.has_user(USER))

    async def open(self):
        """Press push-to-talk or Join, or say the wake word, until the call is up."""
        calls = self.model.calls
        if self.trigger == "press" and self.shared:
            assert "You're in" in (await self.click("Join")).answer
        elif self.trigger == "press":
            await self.session.handle_pushtotalk_reaction(USER, True, self.member)
        else:
            await self.frames(*VOICE)
        await wait_until(lambda: self.active and self.model.calls > calls)

    async def release(self):
        """Take the reaction off again. A call by wake word or button has none."""
        if self.trigger == "press" and not self.shared:
            await self.session.handle_pushtotalk_reaction(USER, False, self.member)

    async def ask(self, question="a question", text="an answer", **kwargs):
        """Speak, and let the model begin to answer. Playback has started."""
        await self.speak()
        if self.manual:
            await self.release()
        before = self.played
        await self.model.answer(question, text, manual=self.manual, **kwargs)
        await wait_until(lambda: self.played > before)

    async def withdraw(self):
        """Take 👂 off, or press Leave. 🎙️ has only the clearing of all reactions."""
        if self.trigger == "press" and self.shared:
            await self.click("Leave")
        elif self.trigger == "press":
            await self.session.handle_reactions_cleared(None)
        else:
            await self.session.handle_consent_reaction(USER, False, self.member)

    async def silent(self):
        """True if no more is played than the one frame that fades out."""
        before = self.played
        await asyncio.sleep(0.1)
        return self.played <= before + 1


@asynccontextmanager
async def stack(model_class, trigger, monkeypatch, **config):
    settings = {
        "AI_SERVICE_PROVIDER": model_class.name,
        "LIVE_READY_CUE": False,
        **config,
    }
    for name, value in settings.items():
        monkeypatch.setattr(Config, name, value)
    monkeypatch.setattr(wakeword, "WakeWordModel", HearsTheVoice)
    async with model_class.Server() as server:
        bot = Stack(model_class(server), trigger)
        player = asyncio.create_task(bot.player())
        try:
            assert await bot.session.initialize_session(bot.ctx)
            await bot.opt_in()
            yield bot
        finally:
            player.cancel()
            await bot.session.cleanup()
