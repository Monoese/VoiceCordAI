"""
Defines the IRealtimeAIServiceManager abstract base class (ABC).

This interface specifies the contract for real-time AI service managers,
allowing the bot to interact with different AI services (like OpenAI, Gemini)
through a common set of methods.
"""

from abc import ABC, abstractmethod
from enum import Enum
from typing import Any, Awaitable, Callable, Dict, Optional, Protocol, Tuple, runtime_checkable

from src.ai_services.events import (
    AttemptCancelSignal,
    CloseReason,
    ContinuityPlan,
    ControlEventSink,
    ProviderCapabilities,
    WindowCloseResult,
    WindowOwner,
)
from src.audio.contracts import OutputPort
from src.exceptions import ValidationError


class TurnSendResult(Enum):
    """Outcome of submitting one recorded turn.

    Only SENT is truthy, so callers that only care about success can keep
    using the result as a bool, while callers that must tell a deliberate
    abort (e.g. consent revoked mid-upload) from a provider failure can
    compare against ABORTED / FAILED.
    """

    SENT = "sent"
    ABORTED = "aborted"
    FAILED = "failed"

    def __bool__(self) -> bool:
        return self is TurnSendResult.SENT


ShouldAbort = Optional[Callable[[], bool]]


class IRealtimeAIServiceManager(ABC):
    """
    Abstract Base Class for a real-time AI service manager.

    This interface defines the common methods that VoiceCog will use to interact
    with an underlying AI service for voice chat functionalities, including
    connection management, sending audio/text, and controlling responses.

    It also defines properties for retrieving service-specific audio formats.
    """

    def __init__(
        self,
        audio_playback_manager: OutputPort,
        service_config: Dict[str, Any],
    ) -> None:
        """
        Initializes the AI service manager.

        Args:
            audio_playback_manager: An OutputPort implementation for handling audio playback.
            service_config: A dictionary containing service-specific configurations,
                            such as API keys, model names, endpoint URLs,
                            initial session parameters, or other settings required by
                            the specific AI service implementation. The following keys
                            are required:
                            - `processing_audio_frame_rate` and `processing_audio_channels`
                            - `response_audio_frame_rate` and `response_audio_channels`
        """
        self._audio_playback_manager: OutputPort = audio_playback_manager
        self._service_config: Dict[str, Any] = service_config

        # --- Audio Format Configuration ---
        # Directly access configuration keys. A KeyError will be raised if a key is
        # missing, which indicates a configuration error that should be fixed.
        try:
            self._processing_audio_format: Tuple[int, int] = (
                service_config["processing_audio_frame_rate"],
                service_config["processing_audio_channels"],
            )

            self._response_audio_format: Tuple[int, int] = (
                service_config["response_audio_frame_rate"],
                service_config["response_audio_channels"],
            )
        except KeyError as e:
            raise ValidationError(
                f"Missing required audio format configuration: {e}"
            ) from e

    @property
    def processing_audio_format(self) -> Tuple[int, int]:
        """
        Returns the audio format required by the AI service for processing input audio.

        Returns:
            A tuple containing (frame_rate: int, channels: int).
        """
        return self._processing_audio_format

    @property
    def response_audio_format(self) -> Tuple[int, int]:
        """
        Returns the audio format of the response audio from the AI service.

        This is used to correctly configure the playback system (e.g., FFmpeg)
        to handle the audio stream received from the service.

        Returns:
            A tuple containing (frame_rate: int, channels: int).
        """
        return self._response_audio_format

    @abstractmethod
    async def connect(
        self,
        on_connect: Callable[[], Awaitable[None]],
        on_disconnect: Callable[[], Awaitable[None]],
    ) -> bool:
        """
        Establishes a connection to the real-time AI service and initializes the session.

        Implementations should handle all necessary setup, including authentication
        and sending any initial configuration or session parameters derived from
        `self._service_config`.

        Args:
            on_connect: An async callback to be invoked upon successful connection.
            on_disconnect: An async callback to be invoked upon disconnection.

        Returns:
            True if the connection and session setup were successful, False otherwise.
        """
        pass

    @abstractmethod
    async def disconnect(self) -> None:
        """
        Closes the connection to the AI service and cleans up any associated resources.

        Implementations should ensure that all tasks related to the connection are
        properly terminated.

        Returns:
            None.
        """
        pass

    @abstractmethod
    def is_connected(self) -> bool:
        """
        Checks if the manager is currently connected to the AI service.

        Implementations should provide the logic to accurately report the
        connection status of the underlying service.

        Returns:
            True if connected, False otherwise.
        """
        pass

    @abstractmethod
    async def cancel_ongoing_response(self) -> bool:
        """
        Attempts to cancel any AI response that is currently being generated or streamed.

        Implementations should send the appropriate cancellation command to the AI service.
        For services where a direct client-side cancellation API is not available or limited,
        this method should perform a best-effort cancellation (e.g., stop local playback,
        cease sending further data if applicable).

        Returns:
            True if cancellation was successfully requested (or best-effort initiated),
            False otherwise.
        """
        pass

    @abstractmethod
    async def send_audio_turn(
        self,
        audio_data: bytes,
        should_abort: ShouldAbort = None,
        *,
        owner_key: object = None,
    ) -> TurnSendResult:
        """Submit a whole turn on one socket, quarantining ambiguous writes."""

    def is_replacing_socket(self) -> bool:
        return False

    def suppress_callbacks(self) -> None:
        """Suppresses stale lifecycle/audio callbacks when switching or shutting down."""
        return None

    async def wait_for_quarantine_reconnect(self) -> bool:
        """Waits briefly if the manager is replacing a quarantined socket."""
        return self.is_connected()

    async def aclose(self) -> None:
        """Releases client resources once the manager is torn down for good."""
        return None


@runtime_checkable
class LiveWindowSession(Protocol):
    """Lease for one active on-demand full-duplex Live conversation window."""

    window_epoch: int
    socket_epoch: int
    session_id: Optional[str]

    def push(self, pcm: bytes) -> bool:
        """Synchronously enqueue mono PCM if the local privacy gate is open."""
        ...

    def gate_close_sync(self, *, quarantine: bool = False) -> None:
        """Synchronously close the audio ingress gate before any lock wait."""
        ...

    async def inject_context(self, text: str) -> None:
        """Append trusted mid-session instructions (e.g. <= 500 tokens)."""
        ...

    async def submit_tool_output(self, call_id: str, output: str) -> None:
        """Submit a local function tool result back to the delegated backend."""
        ...

    async def close(
        self, reason: CloseReason, *, quarantine: bool = False
    ) -> WindowCloseResult:
        """Send session.close and await finalization (bounded by timeout)."""
        ...


@runtime_checkable
class LiveProvider(Protocol):
    """On-demand full-duplex Live provider (disconnected while STANDBY = $0 idle)."""

    capabilities: ProviderCapabilities

    @property
    def processing_audio_format(self) -> Tuple[int, int]: ...

    @property
    def response_audio_format(self) -> Tuple[int, int]: ...

    def config_fingerprint(self) -> str: ...

    def validate_ready(self) -> None: ...

    async def open_window(
        self,
        *,
        window_epoch: int,
        continuity: ContinuityPlan,
        output: OutputPort,
        events: ControlEventSink,
        owner: WindowOwner,
        cancel_signal: AttemptCancelSignal,
        on_ready_check: Optional[Callable[[], bool]] = None,
    ) -> LiveWindowSession: ...

    def suppress_callbacks(self) -> None: ...

    async def aclose(self) -> None: ...


def is_live_provider(provider: Any) -> bool:
    """True when `provider` implements the on-demand LiveProvider contract."""
    return (
        provider is not None
        and callable(getattr(type(provider), "open_window", None))
        and hasattr(provider, "capabilities")
        and "live_window" in getattr(provider.capabilities, "modes", ())
    )

    # Note on internal event handling by implementations:
    # Concrete implementations of this interface are responsible for:
    # 1. Receiving events/data from their respective AI services (e.g., audio chunks for playback,
    #    transcribed text, errors, stream lifecycle events).
    # 2. Using the `self._audio_playback_manager` instance (provided in __init__) to handle audio playback.
    #    This involves calling methods like:
    #    - `self._audio_playback_manager.start_new_audio_stream(stream_id, self.response_audio_format)`
    #    - `self._audio_playback_manager.add_audio_chunk(audio_chunk_bytes)`
    #    - `self._audio_playback_manager.end_audio_stream()`
    #    The `stream_id` would be generated or obtained by the manager to uniquely identify
    #    an AI response audio stream being played.
    #
    # 3. Handling text responses or transcriptions from the AI. This might involve logging,
    #    or if `VoiceCog` needs to act on these directly, a callback mechanism could be
    #    added to the interface (e.g., `register_text_handler(callback)`), though this
    #    is not part of the current interface design for simplicity.
