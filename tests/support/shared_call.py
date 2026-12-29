"""A shared call on the real ingress and mixer, driven by hand, with a fake vendor."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace

from src.ai_services.events import (
    AttemptCancelSignal,
    DelegationFinishedEvent,
    DelegationStartedEvent,
    History,
    ToolBatchRequestedEvent,
    ToolCall,
    TranscriptDeltaEvent,
    WindowClosedEvent,
    WindowCloseResult,
    WindowClosingEvent,
)
from src.ai_services.providers.gemini_live.config import GEMINI_LIVE_CAPABILITIES
from src.ai_services.providers.openai_live.config import OPENAI_LIVE_CAPABILITIES
from src.audio.call_mixer import CallMixer
from src.audio.contracts import CallChunk
from src.audio.ingress import VoiceIngress
from src.bot.session.announcements import Announcements
from src.bot.session.conversation_memory import ConversationMemory
from src.bot.session.live_call import LiveCall, WakeWord
from src.bot.session.call_settings import LiveWindowSettings
from src.core.consent import ConsentRegistry
from tests.support.ingress import tick, write
from tests.support.live_harness import FakeClock, FakeOutput
from tests.support.stack import VOICE

ALICE, BOB, CAROL = 1, 2, 3
MODELS = {
    "openai-live": OPENAI_LIVE_CAPABILITIES,
    "gemini-live": GEMINI_LIVE_CAPABILITIES,  # Listens at another sample rate.
}
SETTINGS = LiveWindowSettings(idle_timeout_s=30, button_idle_s=900, preroll_max_ms=4000)


class HandDrivenMixer(CallMixer):
    """`tick()` is its clock, so it is alive without a thread."""

    def is_alive(self) -> bool:
        return not self._shutdown.is_set()


class Session:
    """What was pushed waits in `queue`, as in the real uplink, until `send()`.

    It ends as the real ones do: silent at once and saying so, then settled by a task
    that no caller can cancel.
    """

    socket_epoch = 1

    def __init__(self, vendor: Vendor, epoch: int, history: History, events) -> None:
        self.vendor, self.history, self.events = vendor, history, events
        self.window_epoch = epoch
        self.session_id: str | None = f"sess_{epoch}"
        self.queue: list[CallChunk] = []
        self.sent: list[CallChunk] = []
        self.open = True
        self.accepts = True
        self.closed_with: tuple[str, bool] | None = None
        self.quarantined = False
        self.settlement: asyncio.Task[WindowCloseResult] | None = None
        self.outputs: list[tuple] = []
        self.finished: list[str] = []
        self.replies: list[str] = []
        self.messages: list[str] = []
        self.notes: list[str] = []
        self.announcements: list[str] = []
        self.may_announce = asyncio.Event()
        self.may_announce.set()

    def _check(self, chunk: CallChunk) -> None:
        permits = self.vendor.consent.snapshot.calls.values()
        if not {t for t, _ in chunk.voices} <= {p.token for p in permits}:
            self.vendor.violations.append(
                f"voice without a permit in {self.window_epoch}"
            )

    def push(self, pcm) -> bool:
        assert isinstance(pcm, CallChunk)
        self._check(pcm)
        if not self.open:
            self.vendor.violations.append("push after gate")
        if not (self.open and self.accepts):
            return False
        self.queue.append(pcm)
        return True

    def send(self) -> None:
        for chunk in self.queue:
            self._check(chunk)
        self.sent += self.queue
        self.queue = []

    def drop_voice_sync(self, token: int) -> None:
        self.queue = [chunk.without(token) for chunk in self.queue]

    def gate_close_sync(self, *, quarantine: bool = False) -> None:
        self.open = False
        self.quarantined |= quarantine
        self.queue.clear()

    def end(self, reason, *, quarantine: bool = False) -> asyncio.Task:
        self.gate_close_sync(quarantine=quarantine)
        if self.settlement is None:
            self.settlement = asyncio.create_task(self._settle(reason))
            self.events(
                WindowClosingEvent(self.window_epoch, self.socket_epoch, reason)
            )
        return self.settlement

    async def close(self, reason, *, quarantine: bool = False) -> WindowCloseResult:
        self.closed_with = reason, quarantine
        return await asyncio.shield(self.end(reason, quarantine=quarantine))

    async def _settle(self, reason) -> WindowCloseResult:
        await self.vendor.may_close.wait()
        self.vendor.connected.discard(self)
        result = self.result(reason, quarantined=self.quarantined)
        self.events(WindowClosedEvent(self.window_epoch, self.socket_epoch, result))
        return result

    def audio(self, ms, *, silent=False, token=1):
        from src.ai_services.events import ReplyAudio
        from src.audio.contracts import PlaybackStreamHandle

        pcm = (b"\0\0" if silent else b"\0\x10") * (24 * ms)
        self.events(
            ReplyAudio(
                self.window_epoch,
                1,
                PlaybackStreamHandle("test", token, (24000, 1)),
                pcm,
            )
        )

    def request(self, key, *tasks, batch=None):
        ids = self.window_epoch, self.socket_epoch
        if not batch:
            self.events(DelegationStartedEvent(*ids, key, key, "responses", 0))
        calls = tuple(ToolCall(t, "run_task", json.dumps({"text": t})) for t in tasks)
        self.events(ToolBatchRequestedEvent(*ids, batch or key, key, key, calls))

    def answered(self, key):
        self.events(
            DelegationFinishedEvent(
                self.window_epoch, self.socket_epoch, key, key, "completed"
            )
        )

    async def typed(self, text, *, can_publish, on_result):
        if not can_publish():
            return False
        assert self.open
        self.messages.append(text)
        on_result(True)
        return True

    async def background(self, text, *, can_publish):
        if can_publish():
            assert self.open
            self.notes.append(text)

    async def announce(self, text, *, can_publish):
        await self.may_announce.wait()
        if not can_publish():
            return False
        assert self.open
        self.announcements.append(text)
        return True

    async def submit_tool_outputs(self, batch_id, outputs, *, can_publish) -> bool:
        if not can_publish():
            return False
        self.replies.extend(output.output for output in outputs)
        self.outputs.append((batch_id, [output.call_id for output in outputs]))
        return True

    def finish_delegation(self, delegation_id: str) -> None:
        self.finished.append(delegation_id)

    def result(self, reason, **changes) -> WindowCloseResult:
        result = WindowCloseResult(
            session_id=self.session_id,
            local_reason=reason,
            server_reason="close_requested",
            finalized=True,
            quarantined=False,
            usage_seconds=1.0,
        )
        return replace(result, **changes)

    def say(self, role, text) -> None:
        self.events(
            TranscriptDeltaEvent(
                self.window_epoch, self.socket_epoch, role, text, None, None
            )
        )

    def hang_up(self, reason="expired") -> None:
        self.end(reason)

    @property
    def voices(self) -> set[int]:
        """Whose voice reached the vendor."""
        chunks = [*self.sent, *self.queue]
        return {self.vendor.whose[t] for c in chunks for t, _ in c.voices}


class Vendor:
    def __init__(self, consent: ConsentRegistry, model: str = "openai-live") -> None:
        self.capabilities = MODELS[model]
        self.processing_audio_format = self.capabilities.input_format
        self.response_audio_format = self.capabilities.output_format
        self.consent = consent
        self.sessions: list[Session] = []
        self.connected: set[Session] = set()
        self.violations: list[str] = []
        self.whose: dict[int, int] = {}
        self.may_open = asyncio.Event()
        self.may_close = asyncio.Event()
        self.may_open.set()
        self.may_close.set()
        self.error: BaseException | None = None
        self.opening = 0

    def validate_ready(self) -> None:
        pass

    def suppress_callbacks(self) -> None:
        pass

    async def aclose(self) -> None:
        self.may_open.set()
        self.may_close.set()

    async def open_window(
        self, *, window_epoch, history, events, cancel_signal, owner, **_
    ) -> Session:
        self.opening += 1
        try:
            return await self._open(window_epoch, history, events, cancel_signal)
        finally:
            self.opening -= 1

    async def _open(
        self, epoch, history, events, signal: AttemptCancelSignal
    ) -> Session:
        ready = asyncio.ensure_future(self.may_open.wait())
        stop = asyncio.ensure_future(signal.wait())
        await asyncio.wait({ready, stop}, return_when=asyncio.FIRST_COMPLETED)
        ready.cancel()
        stop.cancel()
        if signal.cancelled:
            raise RuntimeError("cancelled")
        if self.error is not None:
            raise self.error
        session = Session(self, epoch, history, events)
        self.sessions.append(session)
        self.connected.add(session)
        if len(self.connected) > 1:
            self.violations.append("two connections")
        return session


class CallHarness:
    def __init__(
        self,
        *,
        provider=None,
        output=None,
        board=None,
        text_channel=None,
        deps=None,
        **settings,
    ) -> None:
        self.consent = deps.consent if deps else ConsentRegistry()
        self.memory = deps.memory if deps else ConversationMemory()
        self.clock = deps.news.clock if deps else FakeClock()
        self.news = deps.news if deps else Announcements(self.consent, self.clock)
        self.output = output or FakeOutput()
        self.vendor = Vendor(self.consent)
        self.present = {ALICE, BOB, CAROL}
        self.link_ok = True
        self.notices: list = []
        self.statuses: list = []
        self.seq = 0
        self.call = LiveCall(
            guild_id=10,
            channel_id=20,
            provider=provider or self.vendor,  # type: ignore[arg-type]
            output=self.output,  # type: ignore[arg-type]
            consent=self.consent,
            memory=self.memory,
            is_member_present=self.present.__contains__,
            link_ok=lambda: self.link_ok,
            settings=replace(SETTINGS, **settings),
            news=self.news,
            may_visit=lambda: self.link_ok,
            has_access=lambda _: True,
            on_access_lost=lambda uid: self.call.stop_user(uid, "access"),
            tick_interval_s=None,
            on_notice=self.notices.append,
            board=board,
            text_channel=text_channel,
            on_status_change=self.statuses.append,
        )
        self.ingresses: list[VoiceIngress] = []
        self.attach()

    def attach(self) -> None:
        self.ingress = VoiceIngress(self.consent)
        self.ingresses.append(self.ingress)
        self.mixer = HandDrivenMixer(self.ingress)
        self.call.attach_capture(
            self.mixer,
            reader_epoch=self.ingress.reader_epoch,
        )

    async def settle(self) -> None:
        for _ in range(20):
            await asyncio.sleep(0)

    def join(self, uid, way="button", *, word=None) -> asyncio.Future:
        if way == "word" and word is None:
            word = WakeWord(self.consent.grant(uid).token)
        outcome = self.call.join(uid, f"u{uid}", word)
        permit = self.consent.snapshot.calls.get(uid)
        if permit is not None:
            self.vendor.whose[permit.token] = uid
        return outcome

    async def joined(self, *people, way="button") -> Session:
        for uid in people:
            outcome = self.join(uid, way)
            await self.settle()
            assert outcome.result() == "joined"
        return self.session

    def speak(self, *people, frames=8) -> None:
        """Everybody at once, 20 ms per frame. With nobody it is a silence."""
        for _ in range(frames):
            self.seq += 1
            for uid in people:
                sound = VOICE[self.seq % len(VOICE)]
                write(self.ingress, self.seq, uid=uid, ssrc=uid, sound=sound)
            tick(self.mixer)
            self.clock.advance(0.02)
            if self.seq % 25 == 0:
                self.call.tick()

    async def talk(self, *people, frames=16) -> None:
        self.speak(*people, frames=frames)
        self.speak(frames=40)  # Until the VAD has noticed the end.
        await self.settle()

    async def let(self, seconds: float) -> None:
        """Time passes, in steps of the ticker."""
        while seconds > 0:
            step = min(1.0, seconds)
            self.clock.advance(step)
            self.call.tick()
            seconds -= step
        await self.settle()

    @property
    def session(self) -> Session:
        return self.vendor.sessions[-1]

    @property
    def people(self) -> set[int]:
        return {p.user_id for p in self.call.status.people}

    def check(self) -> None:
        """What must hold after every step, whatever happened."""
        calls = self.consent.snapshot.calls
        assert self.vendor.violations == []
        assert set(calls) == self.people
        for uid in self.people:
            assert self.mixer.hears(uid, calls[uid].token)

    async def close(self) -> None:
        self.vendor.may_open.set()
        self.vendor.may_close.set()
        await self.call.shutdown()
        assert not self.vendor.connected and not self.vendor.opening
        for ingress in self.ingresses:
            ingress.cleanup()
        assert self.vendor.violations == []
