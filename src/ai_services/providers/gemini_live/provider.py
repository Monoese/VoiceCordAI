"""Shared Gemini client with one independently settled interaction per window."""

import asyncio
from collections.abc import Callable
from typing import Any

from google import genai
from google.genai.interactions import APIWebSocketError
from google.genai.types import HttpOptionsDict

from src.ai_services.providers.window_provider import (
    WindowOpenCancelledError,
    WindowProvider,
)
from src.ai_services.events import (
    AttemptCancelSignal,
    SharedCall,
    History,
    ControlEventSink,
    ProviderCapabilities,
    WindowCloseResult,
)
from src.audio.contracts import OutputPort
from src.exceptions import AIConnectionError, ConfigurationError
from src.utils.logger import get_logger

from .config import (
    GeminiLiveSettings,
    build_create_params,
)
from .session import GeminiLiveWindowSession, cancellation_confirmed

logger = get_logger(__name__)

REAP_TIMEOUT_S = 15.0  # The SDK itself never gives up on a request.


class GeminiLiveProvider(WindowProvider[GeminiLiveWindowSession]):
    def __init__(self, service_config: GeminiLiveSettings) -> None:
        super().__init__()
        # Frozen settings; nested containers are copied where they are handed out.
        self._config = service_config
        self._client: genai.Client | None = None
        self._reapers: set[asyncio.Task[None]] = set()
        self._cleanup_ok = True

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._config.capabilities

    @property
    def processing_audio_format(self) -> tuple[int, int]:
        return self._config.capabilities.input_format

    @property
    def response_audio_format(self) -> tuple[int, int]:
        return self._config.capabilities.output_format

    def validate_ready(self) -> None:
        if not (self._config.api_key or "").strip():
            raise ConfigurationError("GEMINI_API_KEY is required for gemini-live.")
        if not (self._config.model or "").strip():
            raise ConfigurationError("GEMINI_LIVE_MODEL is required for gemini-live.")

    async def open_window(
        self,
        *,
        window_epoch: int,
        history: History,
        output: OutputPort,
        events: ControlEventSink,
        owner: SharedCall,
        cancel_signal: AttemptCancelSignal,
        on_ready_check: Callable[[], bool] | None = None,
    ) -> GeminiLiveWindowSession:
        self.validate_ready()
        self._cleanup_ok = True
        if self._suppressed:
            raise AIConnectionError("Gemini Live provider shut down")
        if self._client is None:
            # A retry of a billable POST could create a second interaction.
            options: HttpOptionsDict = {
                "api_version": self._config.api_version,
                "retry_options": {"attempts": 1},
            }
            if base_url := self._config.base_url:
                options["base_url"] = base_url
            self._client = genai.Client(
                api_key=self._config.api_key, http_options=options
            )

        return await self._open_shielded(
            self._open(
                window_epoch,
                history,
                output,
                self._unless_suppressed(events),
                cancel_signal,
                on_ready_check,
            ),
            cancel_signal,
        )

    async def wait_for_pending_creates(self, signal: AttemptCancelSignal) -> bool:
        if not self._reapers:
            return self._cleanup_ok
        # Leaving cancels the wait, never the cleanup of the previous interaction.
        stop = asyncio.create_task(signal.wait())
        try:
            for reaper in tuple(self._reapers):
                await asyncio.wait((reaper, stop), return_when=asyncio.FIRST_COMPLETED)
                if signal.cancelled:
                    break
        finally:
            stop.cancel()
            await asyncio.gather(stop, return_exceptions=True)
        return self._cleanup_ok and not signal.cancelled

    async def _cancel_opened(
        self, session: GeminiLiveWindowSession, signal: AttemptCancelSignal
    ) -> WindowCloseResult:
        return await session.cancel_open(signal)

    async def _open(
        self,
        window_epoch: int,
        history: History,
        output: OutputPort,
        events: ControlEventSink,
        signal: AttemptCancelSignal,
        ready: Callable[[], bool] | None,
    ) -> GeminiLiveWindowSession:
        assert self._client is not None
        session = GeminiLiveWindowSession(
            client=self._client,
            window_epoch=window_epoch,
            socket_epoch=next(self._socket_epoch),
            output=output,
            events=events,
            on_settled=self._sessions.discard,
            on_orphaned_create=self._reap_create,
            config=self._config,
        )
        timeout = self._config.start_timeout_s
        try:
            async with asyncio.timeout(timeout):
                if not signal.cancelled:
                    params = build_create_params(self._config, history)
                    await session.start(params, timeout, signal)
        except Exception as exc:
            if not signal.cancelled:
                if not await session.discard_attempt():
                    raise AIConnectionError("Gemini Live cleanup unconfirmed") from None
                if isinstance(exc, APIWebSocketError):
                    if exc.server_code or exc.close_code not in (None, 1006):
                        raise AIConnectionError(
                            "Gemini Live connection refused"
                        ) from None
                    if exc.http_status is None and exc.close_code == 1006:
                        raise ConnectionResetError from None
                raise

        if not signal.cancelled and ready is not None:
            try:
                if not ready():
                    signal.cancel()
            except Exception:
                await session.close("error", quarantine=True)
                raise
        if signal.cancelled:
            raise WindowOpenCancelledError(await self._cancel_opened(session, signal))
        self._sessions.add(session)
        return session

    def _reap_create(
        self, create_task: asyncio.Task[Any], cancel_timeout: float
    ) -> None:
        """Cancel any server-side interaction whose create() completes after timeout/abort."""
        client = self._client
        self._cleanup_ok = False
        if client is None:
            return

        async def _reap() -> None:
            try:
                async with asyncio.timeout(REAP_TIMEOUT_S):
                    interaction = await create_task
            except BaseException:
                return
            interaction_id = getattr(interaction, "id", None)
            if not interaction_id:
                return
            try:
                async with asyncio.timeout(min(5, cancel_timeout)):
                    result = await client.aio.interactions.cancel(
                        interaction_id, api_version=self._config.api_version
                    )
                self._cleanup_ok = cancellation_confirmed(result, interaction_id)
            except Exception as exc:
                logger.warning(
                    "Gemini Live reaper cancel failed for interaction=%s (%s).",
                    interaction_id,
                    type(exc).__name__,
                )

        task = asyncio.create_task(_reap())
        self._reapers.add(task)
        task.add_done_callback(self._reapers.discard)

    async def aclose(self) -> None:
        try:
            await self._close_windows()
            if self._reapers:
                close_timeout = self._config.close_timeout_s
                try:
                    async with asyncio.timeout(close_timeout):
                        await asyncio.gather(
                            *list(self._reapers), return_exceptions=True
                        )
                except TimeoutError:
                    for reaper in list(self._reapers):
                        reaper.cancel()
                    await asyncio.gather(*list(self._reapers), return_exceptions=True)
        finally:
            if self._client is not None:
                await self._client.aio.aclose()
                self._client = None
