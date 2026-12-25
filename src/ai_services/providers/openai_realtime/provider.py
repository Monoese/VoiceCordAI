"""One independent, non-resumable WebSocket per Realtime window."""

import asyncio
import hashlib
import json
from collections.abc import Callable

from openai import AsyncOpenAI

from src.ai_services.events import (
    AttemptCancelSignal,
    ContinuityPlan,
    ControlEventSink,
    ProviderCapabilities,
    WindowOwner,
)
from src.ai_services.providers.window_provider import WindowProvider
from src.audio.contracts import OutputPort
from src.exceptions import AIConnectionError, ConfigurationError

from .config import OPENAI_REALTIME_CAPABILITIES, OpenAIRealtimeSettings
from .session import OpenAIRealtimeWindowSession


class OpenAIRealtimeProvider(WindowProvider[OpenAIRealtimeWindowSession]):
    capabilities: ProviderCapabilities = OPENAI_REALTIME_CAPABILITIES
    processing_audio_format: tuple[int, int] = capabilities.input_format
    response_audio_format: tuple[int, int] = capabilities.output_format

    def __init__(self, service_config: OpenAIRealtimeSettings) -> None:
        super().__init__()
        self._config = service_config
        self._client: AsyncOpenAI | None = None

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

        session = OpenAIRealtimeWindowSession(
            window_epoch=window_epoch,
            socket_epoch=next(self._socket_epoch),
            manual=owner.consent_source == "ptt",
            config=self._config,
            output=output,
            events=self._unless_suppressed(events),
            on_settled=self._sessions.discard,
        )
        # Before it is open, so that `aclose` also waits for a failed attempt to end.
        self._sessions.add(session)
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

    async def aclose(self) -> None:
        try:
            await self._close_windows()
        finally:
            if self._client is not None:
                await self._client.close()
                self._client = None
