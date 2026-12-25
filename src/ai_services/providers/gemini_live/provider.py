"""Shared Gemini client with one independently settled interaction per window."""

import asyncio
from collections.abc import Callable
from functools import partial
from itertools import count
from typing import Any

from google import genai
from google.genai.types import HttpOptionsDict

from src.ai_services.interface import LiveProviderBase
from src.ai_services.events import (
    AttemptCancelSignal,
    ContinuityPlan,
    ControlEvent,
    ControlEventSink,
    ProviderCapabilities,
    WindowCloseResult,
    WindowOwner,
)
from src.audio.contracts import OutputPort
from src.exceptions import AIConnectionError, ConfigurationError
from src.utils.logger import get_logger

from .config import (
    GeminiLiveSettings,
    build_create_params,
    compute_config_fingerprint,
)
from .session import GeminiLiveWindowSession
from .turn_session import GeminiTurnSession

logger = get_logger(__name__)


class GeminiLiveOpenCancelledError(AIConnectionError):
    def __init__(self, result: WindowCloseResult) -> None:
        super().__init__("Gemini Live window opening cancelled")
        self.result = result


class GeminiLiveProvider(LiveProviderBase):
    def __init__(
        self, audio_playback_manager: OutputPort, service_config: GeminiLiveSettings
    ) -> None:
        # Frozen settings; nested containers are copied where they are handed out.
        self._config = service_config
        self._client: genai.Client | None = None
        self._socket_epoch = count(1)
        self._sessions: set[GeminiLiveWindowSession] = set()
        self._opening: dict[
            asyncio.Task[GeminiLiveWindowSession], AttemptCancelSignal
        ] = {}
        self._reapers: set[asyncio.Task[None]] = set()
        self._suppressed = False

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
            raise ConfigurationError(
                f"GEMINI_API_KEY is required for {self._config.provider_label}."
            )
        if not (self._config.model or "").strip():
            raise ConfigurationError(
                f"{self._config.model_env} is required for {self._config.provider_label}."
            )

    def config_fingerprint(self) -> str:
        return compute_config_fingerprint(self._config)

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
    ) -> GeminiLiveWindowSession:
        self.validate_ready()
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

        def emit(event: ControlEvent) -> None:
            if not self._suppressed:
                events(event)

        # Never interrupt create before we have the ID needed to cancel it.
        attempt = asyncio.create_task(
            self._open(
                window_epoch,
                continuity,
                output,
                emit,
                owner,
                cancel_signal,
                on_ready_check,
            )
        )
        self._opening[attempt] = cancel_signal
        try:
            session = await asyncio.shield(attempt)
            # A signal may arrive while the shield schedules our wakeup.
            if cancel_signal.cancelled:
                raise GeminiLiveOpenCancelledError(
                    await session.cancel_open(cancel_signal)
                )
            session.activate()
            return session
        except asyncio.CancelledError:
            cancel_signal.cancel()
            try:
                session = await asyncio.shield(attempt)
            except Exception:
                pass  # The attempt already cleaned up.
            else:
                await session.cancel_open(cancel_signal)
            raise
        finally:
            self._opening.pop(attempt, None)

    async def _open(
        self,
        window_epoch: int,
        plan: ContinuityPlan,
        output: OutputPort,
        events: ControlEventSink,
        owner: WindowOwner,
        signal: AttemptCancelSignal,
        ready: Callable[[], bool] | None,
    ) -> GeminiLiveWindowSession:
        assert self._client is not None
        can_store = self._config.capabilities.continuity != "none"
        stored = plan.store and can_store
        previous = plan.fork_session_id if stored and plan.mode == "fork" else None
        manual = (
            self._config.capabilities.manual_turns and owner.consent_source == "ptt"
        )
        vad_mode = "manual" if manual else "auto"
        session_type = GeminiLiveWindowSession
        if self._config.capabilities.turn_boundaries:
            session_type = partial(GeminiTurnSession, manual=manual)
        while True:
            session = session_type(
                client=self._client,
                window_epoch=window_epoch,
                socket_epoch=next(self._socket_epoch),
                output=output,
                events=events,
                on_settled=self._sessions.discard,
                on_orphaned_create=self._reap_create,
                config=self._config,
                stored=stored,
            )
            timeout = self._config.start_timeout_s
            if previous:
                timeout = self._config.fork_timeout_ms / 1000
            try:
                async with asyncio.timeout(timeout):
                    if not signal.cancelled:
                        params = build_create_params(
                            self._config, plan, previous, vad_mode=vad_mode
                        )
                        await session.start(params, timeout, signal)
            except Exception:
                if not signal.cancelled:
                    # Failed resumption is internal. Closing the window here
                    # would also tear down the policy's pending fresh attempt.
                    await session.discard_attempt()
                    if not previous or session.started:
                        raise
                    previous = None
                    continue

            if not signal.cancelled and ready is not None:
                try:
                    if not ready():
                        signal.cancel()
                except Exception:
                    await session.close("error", quarantine=True)
                    raise
            if signal.cancelled:
                raise GeminiLiveOpenCancelledError(await session.cancel_open(signal))
            self._sessions.add(session)
            return session

    def _reap_create(
        self, create_task: asyncio.Task[Any], cancel_timeout: float
    ) -> None:
        """Cancel any server-side interaction whose create() completes after timeout/abort."""
        client = self._client
        if client is None:
            return

        async def _reap() -> None:
            try:
                interaction = await create_task
            except BaseException:
                return
            interaction_id = getattr(interaction, "id", None)
            if not interaction_id:
                return
            try:
                async with asyncio.timeout(cancel_timeout):
                    await client.aio.interactions.cancel(
                        interaction_id, api_version=self._config.api_version
                    )
            except Exception as exc:
                logger.warning(
                    "Gemini Live reaper cancel failed for interaction=%s (%s).",
                    interaction_id,
                    type(exc).__name__,
                )

        task = asyncio.create_task(_reap())
        self._reapers.add(task)
        task.add_done_callback(self._reapers.discard)

    def suppress_callbacks(self) -> None:
        self._suppressed = True
        for signal in self._opening.values():
            signal.cancel("disconnect")
        for session in self._sessions:
            session.gate_close_sync()

    async def aclose(self) -> None:
        self.suppress_callbacks()
        await asyncio.gather(*list(self._opening), return_exceptions=True)
        try:
            await asyncio.gather(
                *(session.close("disconnect") for session in list(self._sessions)),
                return_exceptions=True,
            )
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
