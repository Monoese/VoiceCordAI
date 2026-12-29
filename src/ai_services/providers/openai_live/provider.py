"""On-demand Live sockets. The SDK client is shared, the sockets never are."""

import asyncio
import os
from collections.abc import Callable
from typing import Any, cast

from openai import AsyncOpenAI, APIConnectionError, APITimeoutError
from websockets.exceptions import ConnectionClosed
from openai.types.websocket_connection_options import WebSocketConnectionOptions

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
)
from src.audio.contracts import OutputPort
from src.exceptions import AIConnectionError, ConfigurationError

from .config import (
    OPENAI_LIVE_CAPABILITIES,
    PCM_24KHZ,
    build_delegation_param,
    effective_instructions,
    compute_safety_identifier,
    OpenAILiveSettings,
)
from .session import OpenAILiveWindowSession


_EPHEMERAL_SAFETY_HMAC_KEY = os.urandom(32)


class OpenAILiveProvider(WindowProvider[OpenAILiveWindowSession]):
    capabilities: ProviderCapabilities = OPENAI_LIVE_CAPABILITIES
    processing_audio_format: tuple[int, int] = capabilities.input_format
    response_audio_format: tuple[int, int] = capabilities.output_format

    def __init__(self, service_config: OpenAILiveSettings) -> None:
        super().__init__()
        # Frozen settings; nested containers are copied where they are handed out.
        self._config = service_config
        self.capabilities = OPENAI_LIVE_CAPABILITIES._replace(
            pi_tools=service_config.delegation_mode == "local"
        )
        # Defer client construction so validate_ready can report missing credentials
        # as a ConfigurationError even if the process has no default API key.
        self._client: AsyncOpenAI | None = None

    def validate_ready(self) -> None:
        config = self._config
        if not (config.api_key or "").strip():
            raise ConfigurationError("OPENAI_API_KEY is required for openai-live.")
        config.validate()

    def _start_params(self, owner: SharedCall, history: History) -> dict[str, Any]:
        config = self._config
        secret = config.safety_hmac_key or _EPHEMERAL_SAFETY_HMAC_KEY
        if isinstance(secret, str):
            secret = secret.encode()
        params: dict[str, Any] = {
            "model": config.model,
            "instructions": effective_instructions(config),
            "audio": {"format": PCM_24KHZ, "output": {"voice": config.voice}},
            "store": False,
            "safety_identifier": compute_safety_identifier(
                owner.guild_id, owner.subject, secret
            ),
            "delegation": build_delegation_param(config),
        }
        if eagerness := config.speech_eagerness:
            params["speech_eagerness"] = eagerness
        if history:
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
                for message in history
            ]
        return params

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
    ) -> OpenAILiveWindowSession:
        self.validate_ready()
        if self._suppressed:
            raise AIConnectionError("Live provider shut down")
        if self._client is None:
            self._client = AsyncOpenAI(
                api_key=self._config.api_key,
                websocket_base_url=self._config.websocket_base_url,
            )

        return await self._open_shielded(
            self._open(
                window_epoch,
                history,
                output,
                self._unless_suppressed(events),
                owner,
                cancel_signal,
                on_ready_check,
            ),
            cancel_signal,
        )

    async def _open(
        self,
        window_epoch: int,
        history: History,
        output: OutputPort,
        events: ControlEventSink,
        owner: SharedCall,
        signal: AttemptCancelSignal,
        ready: Callable[[], bool] | None,
    ) -> OpenAILiveWindowSession:
        assert self._client is not None
        live = self._client.live
        options = cast(
            WebSocketConnectionOptions, dict(self._config.websocket_connection_options)
        )
        params = self._start_params(owner, history)
        session = OpenAILiveWindowSession(
            window_epoch=window_epoch,
            socket_epoch=next(self._socket_epoch),
            output=output,
            events=events,
            on_settled=self._sessions.discard,
            config=self._config,
        )
        try:
            async with asyncio.timeout(self._config.start_timeout_s):
                if not signal.cancelled:
                    manager = live.connect(
                        on_reconnecting=None,
                        websocket_connection_options=options,
                    )
                    await session.start(manager, params, signal)
        except Exception as exc:
            if session.session_id is not None:
                # A remote session exists even if activation failed. Settle it.
                await session.close("error", quarantine=True)
                raise
            try:
                async with asyncio.timeout(min(5, self._config.close_timeout_s)):
                    closed = await session.discard_transport()
            except TimeoutError:
                closed = False
            if not closed:
                raise AIConnectionError("OpenAI Live cleanup unconfirmed") from None
            if not signal.cancelled:
                if isinstance(exc, APITimeoutError):
                    raise TimeoutError from None
                if isinstance(exc, APIConnectionError) and isinstance(
                    exc.__cause__, (OSError, ConnectionClosed)
                ):
                    raise exc.__cause__ from None
                raise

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
            raise WindowOpenCancelledError(result)

        self._sessions.add(session)
        return session

    async def aclose(self) -> None:
        try:
            await self._close_windows()
        finally:
            if self._client is not None:
                await self._client.close()
