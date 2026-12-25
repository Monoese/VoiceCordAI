"""One independent, non-resumable WebSocket per Realtime window."""

import asyncio
import hashlib
import json
from collections.abc import Callable
from itertools import count

from openai import AsyncOpenAI

from src.ai_services.events import (
    AttemptCancelSignal,
    ContinuityPlan,
    ControlEvent,
    ControlEventSink,
    ProviderCapabilities,
    WindowOwner,
)
from src.ai_services.interface import LiveProvider
from src.audio.contracts import OutputPort
from src.exceptions import AIConnectionError, ConfigurationError

from .config import OPENAI_REALTIME_CAPABILITIES, OpenAIRealtimeSettings
from .session import OpenAIRealtimeWindowSession


class OpenAIRealtimeProvider(LiveProvider):
    capabilities: ProviderCapabilities = OPENAI_REALTIME_CAPABILITIES
    processing_audio_format: tuple[int, int] = capabilities.input_format
    response_audio_format: tuple[int, int] = capabilities.output_format

    def __init__(
        self, audio_playback_manager: OutputPort, service_config: OpenAIRealtimeSettings
    ) -> None:
        self._config = service_config
        self._socket_epoch = count(1)
        self._client: AsyncOpenAI | None = None
        self._sessions: set[OpenAIRealtimeWindowSession] = set()
        self._opening: dict[asyncio.Future[None], AttemptCancelSignal] = {}
        self._suppressed = False

    def validate_ready(self) -> None:
        self._config.validate()
        if not (self._config.api_key or "").strip():
            raise ConfigurationError("OPENAI_API_KEY is required for openai.")

    def config_fingerprint(self) -> str:
        config = self._config
        identity = json.dumps(
            [config.model, config.instructions, config.voice, config.delegation_mode]
        )
        return hashlib.sha256(identity.encode()).hexdigest()

    async def open_window(
        self,
        *,
        window_epoch: int,
        continuity: ContinuityPlan,
        output: OutputPort,
        events: ControlEventSink,
        owner: WindowOwner,
        cancel_signal: AttemptCancelSignal,
        on_ready_check: Callable[[], bool] | None = None,
    ) -> OpenAIRealtimeWindowSession:
        self.validate_ready()
        if self._suppressed or cancel_signal.cancelled:
            raise AIConnectionError("Realtime opening cancelled.")
        if self._client is None:
            self._client = AsyncOpenAI(
                api_key=self._config.api_key,
                websocket_base_url=self._config.websocket_base_url,
            )

        def emit(event: ControlEvent) -> None:
            if not self._suppressed:
                events(event)

        session = OpenAIRealtimeWindowSession(
            window_epoch=window_epoch,
            socket_epoch=next(self._socket_epoch),
            manual=owner.consent_source == "ptt",
            config=self._config,
            output=output,
            events=emit,
            on_settled=self._sessions.discard,
        )
        settled = asyncio.get_running_loop().create_future()
        self._opening[settled] = cancel_signal
        try:
            setup = asyncio.create_task(
                session.start(self._client, continuity, cancel_signal)
            )
            cancelled = asyncio.create_task(cancel_signal.wait())
            try:
                async with asyncio.timeout(self._config.start_timeout_s):
                    await asyncio.wait(
                        (setup, cancelled), return_when=asyncio.FIRST_COMPLETED
                    )
            finally:
                setup.cancel()
                cancelled.cancel()
                await asyncio.gather(setup, cancelled, return_exceptions=True)

            if not cancel_signal.cancelled:
                setup.result()
                if on_ready_check is not None and not on_ready_check():
                    cancel_signal.cancel()
            if cancel_signal.cancelled:
                raise AIConnectionError("Realtime opening cancelled.")
            self._sessions.add(session)
            session.activate()
            return session
        except asyncio.CancelledError:
            cancel_signal.cancel()
            await session.close("open_cancelled", quarantine=cancel_signal.quarantine)
            raise
        except Exception:
            await session.close(
                cancel_signal.reason or "error", quarantine=cancel_signal.quarantine
            )
            raise
        finally:
            self._opening.pop(settled)
            settled.set_result(None)

    def suppress_callbacks(self) -> None:
        self._suppressed = True
        for signal in self._opening.values():
            signal.cancel("disconnect")
        for session in self._sessions:
            session.gate_close_sync()

    async def aclose(self) -> None:
        self.suppress_callbacks()
        await asyncio.gather(*(asyncio.shield(f) for f in self._opening))
        try:
            await asyncio.gather(*(s.close("disconnect") for s in self._sessions))
        finally:
            if self._client is not None:
                await self._client.close()
                self._client = None
