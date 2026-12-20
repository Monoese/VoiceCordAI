"""On-demand Live sockets. The SDK client is shared, the sockets never are."""

import asyncio
import os
from collections.abc import Callable
from itertools import count
from typing import Any, cast

from openai import AsyncOpenAI
from openai.types.websocket_connection_options import WebSocketConnectionOptions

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

from .config import (
    OPENAI_LIVE_CAPABILITIES,
    PCM_24KHZ,
    build_delegation_param,
    effective_instructions,
    compute_config_fingerprint,
    compute_safety_identifier,
    OpenAILiveSettings,
)
from .session import OpenAILiveWindowSession


_EPHEMERAL_SAFETY_HMAC_KEY = os.urandom(32)


class LiveWindowOpenCancelledError(AIConnectionError):
    """Activation was revoked. The remote attempt has already settled."""

    def __init__(self, result: WindowCloseResult) -> None:
        super().__init__("Live window opening cancelled")
        self.result = result


class OpenAILiveProvider(LiveProviderBase):
    capabilities: ProviderCapabilities = OPENAI_LIVE_CAPABILITIES
    processing_audio_format: tuple[int, int] = capabilities.input_format
    response_audio_format: tuple[int, int] = capabilities.output_format

    def __init__(
        self, audio_playback_manager: OutputPort, service_config: OpenAILiveSettings
    ) -> None:
        # Frozen settings; nested containers are copied where they are handed out.
        self._config = service_config
        self._socket_epoch = count(1)
        self._sessions: set[OpenAILiveWindowSession] = set()
        self._opening: dict[
            asyncio.Task[OpenAILiveWindowSession], AttemptCancelSignal
        ] = {}
        self._suppressed = False
        # Defer client construction so validate_ready can report missing credentials
        # as a ConfigurationError even if the process has no default API key.
        self._client: AsyncOpenAI | None = None

    def validate_ready(self) -> None:
        config = self._config
        if not (config.api_key or "").strip():
            raise ConfigurationError("OPENAI_API_KEY is required for openai-live.")
        if (
            config.delegation_mode == "cloud"
            and (config.enable_web_search or config.tools)
            and not (config.backend_model or "").strip()
        ):
            raise ConfigurationError(
                "LIVE_BACKEND_MODEL is required for Responses delegation."
            )

    def config_fingerprint(self) -> str:
        return compute_config_fingerprint(self._config)

    def _start_params(
        self, owner: WindowOwner, plan: ContinuityPlan, fork: bool
    ) -> dict[str, Any]:
        config = self._config
        params: dict[str, Any] = {"audio": {"format": PCM_24KHZ}, "store": plan.store}
        delegation = build_delegation_param(config)
        if delegation and not (fork and config.delegation_mode == "local"):
            params["delegation"] = delegation
        if fork:
            return params

        if eagerness := config.speech_eagerness:
            params["speech_eagerness"] = eagerness
        secret = config.safety_hmac_key or _EPHEMERAL_SAFETY_HMAC_KEY
        if isinstance(secret, str):
            secret = secret.encode()
        params.update(
            model=config.model,
            instructions=effective_instructions(config),
            safety_identifier=compute_safety_identifier(
                owner.guild_id, owner.user_id, secret
            ),
            delegation=delegation,
        )
        params["audio"]["output"] = {"voice": config.voice}
        if plan.initial_input:
            params["input"] = [
                {
                    "type": "message",
                    "role": message.role,
                    "content": [
                        {
                            "type": "output_text"
                            if message.role == "assistant"
                            else "input_text",
                            "text": message.text,
                        }
                    ],
                }
                for message in plan.initial_input
            ]
        return params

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
    ) -> OpenAILiveWindowSession:
        self.validate_ready()
        if self._suppressed:
            raise AIConnectionError("Live provider shut down")
        if self._client is None:
            self._client = AsyncOpenAI(
                api_key=self._config.api_key,
                websocket_base_url=self._config.websocket_base_url,
            )

        def emit(event: ControlEvent) -> None:
            if not self._suppressed:
                events(event)

        # Even Task.cancel() must not tear down a potentially billable session.start.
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
            # Cancellation can also arrive while the shield schedules our wakeup.
            if cancel_signal.cancelled:
                result = await session.close(
                    cancel_signal.reason or "open_cancelled",
                    quarantine=cancel_signal.quarantine,
                )
                raise LiveWindowOpenCancelledError(result)
            session.activate()
            return session
        except asyncio.CancelledError:
            cancel_signal.cancel()
            try:
                session = await asyncio.shield(attempt)
            except Exception:
                pass  # The attempt cleaned up its transport before raising.
            else:
                await session.close(
                    "open_cancelled", quarantine=cancel_signal.quarantine
                )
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
    ) -> OpenAILiveWindowSession:
        assert self._client is not None
        live = self._client.live
        options = cast(
            WebSocketConnectionOptions, dict(self._config.websocket_connection_options)
        )
        fork_id = plan.fork_session_id if plan.mode == "fork" else None
        while True:
            params = self._start_params(owner, plan, bool(fork_id))
            session = OpenAILiveWindowSession(
                window_epoch=window_epoch,
                socket_epoch=next(self._socket_epoch),
                output=output,
                events=events,
                on_settled=self._sessions.discard,
                config=self._config,
                stored=plan.store,
                routing_mode="client"
                if self._config.delegation_mode == "local"
                else "responses"
                if params.get("delegation")
                else "disabled",
            )
            timeout = self._config.start_timeout_s
            if fork_id:
                timeout = self._config.fork_timeout_ms / 1000
            try:
                async with asyncio.timeout(timeout):
                    if not signal.cancelled:
                        manager = (
                            live.forks.connect(
                                session_id=fork_id,
                                on_reconnecting=None,
                                websocket_connection_options=options,
                            )
                            if fork_id
                            else live.connect(
                                on_reconnecting=None,
                                websocket_connection_options=options,
                            )
                        )
                        await session.start(manager, params, signal)
            except Exception:
                if session.session_id is not None:
                    # A callback failed after startup. Never fall back from an
                    # already billable session to a second socket.
                    await session.close("error", quarantine=True)
                    raise
                await session.discard_transport()
                if not signal.cancelled:
                    if not fork_id:
                        raise
                    fork_id = None
                    continue

            if not signal.cancelled and ready is not None:
                try:
                    if not ready():
                        signal.cancel()
                except Exception:
                    await session.close("error", quarantine=True)
                    raise
            if signal.cancelled:
                result = await session.close(
                    signal.reason or "open_cancelled", quarantine=signal.quarantine
                )
                raise LiveWindowOpenCancelledError(result)

            self._sessions.add(session)
            return session

    def suppress_callbacks(self) -> None:
        self._suppressed = True
        for signal in self._opening.values():
            signal.cancel("disconnect")
        for session in self._sessions:
            session.gate_close_sync()

    async def aclose(self) -> None:
        self.suppress_callbacks()
        await asyncio.gather(*self._opening, return_exceptions=True)
        try:
            await asyncio.gather(*(s.close("disconnect") for s in self._sessions))
        finally:
            if self._client is not None:
                await self._client.close()
