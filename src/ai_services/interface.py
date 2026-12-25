"""
Defines the IRealtimeAIServiceManager abstract base class (ABC).

This interface specifies the contract for real-time AI service managers,
allowing the bot to interact with different AI services (like OpenAI, Gemini)
through a common set of methods.
"""

import asyncio
from abc import ABC, abstractmethod
from enum import Enum
from typing import Protocol, TypeGuard, runtime_checkable
from collections.abc import Awaitable, Callable

from src.ai_services.events import (
    AttemptCancelSignal,
    CloseReason,
    ContinuityPlan,
    ControlEventSink,
    ProviderCapabilities,
    ToolOutput,
    WindowCloseResult,
    WindowOwner,
)
from src.audio.contracts import OutputPort
from src.core.tasks import TaskRequest, TaskResult, TaskUpdate, CancelCause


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


ShouldAbort = Callable[[], bool] | None


class TurnProviderSettings(Protocol):
    """What every Turn manager reads from its typed, frozen settings object."""

    @property
    def api_key(self) -> str | None: ...

    @property
    def model_name(self) -> str: ...

    @property
    def connection_timeout(self) -> float: ...

    @property
    def processing_audio_format(self) -> tuple[int, int]: ...

    @property
    def response_audio_format(self) -> tuple[int, int]: ...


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
        service_config: TurnProviderSettings,
    ) -> None:
        """
        Initializes the AI service manager.

        Args:
            audio_playback_manager: An OutputPort implementation for handling audio playback.
            service_config: The provider's frozen settings (for example
                `OpenAIRealtimeSettings`), built fresh for this manager.
        """
        self._audio_playback_manager: OutputPort = audio_playback_manager
        self._service_config: TurnProviderSettings = service_config
        self._processing_audio_format: tuple[int, int] = (
            service_config.processing_audio_format
        )
        self._response_audio_format: tuple[int, int] = (
            service_config.response_audio_format
        )

    @property
    def processing_audio_format(self) -> tuple[int, int]:
        """
        Returns the audio format required by the AI service for processing input audio.

        Returns:
            A tuple containing (frame_rate: int, channels: int).
        """
        return self._processing_audio_format

    @property
    def response_audio_format(self) -> tuple[int, int]:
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

    def set_turn_error_listener(self, listener: Callable[[str], None] | None) -> None:
        """Optionally report deferred provider errors."""
        return None

    def suppress_owner(self, owner_key: object = None) -> asyncio.Task[bool] | None:
        """Suppress this owner, falling back to cancelling the current response."""
        return asyncio.create_task(self.cancel_ongoing_response())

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
    session_id: str | None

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
class ManualTurnSession(LiveWindowSession, Protocol):
    """A window whose push-to-talk owner decides when the utterance ends.

    With `capabilities.manual_turns`, a window whose `owner.consent_source` is
    "ptt" holds exactly one utterance and its answer: no server turn detection.
    Every other window detects turns on the server and may hold many.
    """

    def end_utterance(self) -> bool:
        """Ask for the answer once all pushed audio is sent. False if gated.

        Synchronous like `push`. Nothing may be pushed afterwards. The gate still
        applies: closing it before the end was sent means no answer is requested.
        """
        ...


type PublishCheck = Callable[[], bool]


@runtime_checkable
class TaskWindowSession(LiveWindowSession, Protocol):
    async def submit_tool_outputs(
        self,
        batch_id: str,
        outputs: tuple[ToolOutput, ...],
        *,
        can_publish: PublishCheck,
    ) -> bool: ...
    async def append_commentary(
        self, content: str, *, delegation_id: str | None, can_publish: PublishCheck
    ) -> bool: ...
    async def append_thinking(
        self, content: str, *, delegation_id: str | None, can_publish: PublishCheck
    ) -> bool: ...
    def finish_client_delegation(self, delegation_id: str) -> None: ...


class LocalTaskHandle(Protocol):
    @property
    def job_id(self) -> str: ...
    @property
    def streaming(self) -> bool: ...
    async def wait_streaming(self) -> bool: ...
    async def run(self) -> TaskResult: ...
    async def amend(self, request: TaskRequest) -> bool: ...
    def abort_sync(self, cause: CancelCause) -> None: ...
    async def aclose(self) -> None: ...


class LocalTaskRunner(Protocol):
    def reserve(
        self,
        request: TaskRequest,
        *,
        on_update: Callable[[TaskUpdate], None],
        can_send: PublishCheck,
        can_prompt: PublishCheck,
    ) -> LocalTaskHandle: ...
    async def aclose(self) -> None: ...


@runtime_checkable
class LiveProvider(Protocol):
    """On-demand full-duplex Live provider (disconnected while STANDBY = $0 idle)."""

    @property
    def capabilities(self) -> ProviderCapabilities: ...

    @property
    def processing_audio_format(self) -> tuple[int, int]: ...

    @property
    def response_audio_format(self) -> tuple[int, int]: ...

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
        on_ready_check: Callable[[], bool] | None = None,
    ) -> LiveWindowSession: ...

    def suppress_callbacks(self) -> None: ...

    async def aclose(self) -> None: ...


class LiveProviderBase(ABC):
    """Nominal provider contract for lifecycle management and mode selection."""

    @property
    @abstractmethod
    def capabilities(self) -> ProviderCapabilities: ...

    @property
    @abstractmethod
    def processing_audio_format(self) -> tuple[int, int]: ...

    @property
    @abstractmethod
    def response_audio_format(self) -> tuple[int, int]: ...

    @abstractmethod
    def config_fingerprint(self) -> str: ...

    @abstractmethod
    def validate_ready(self) -> None: ...

    @abstractmethod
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
    ) -> LiveWindowSession: ...

    def suppress_callbacks(self) -> None:
        """Optionally silence callbacks before teardown."""
        return None

    async def aclose(self) -> None:
        """Optionally release client resources."""
        return None


def is_live_provider(provider: object) -> TypeGuard[LiveProviderBase]:
    return isinstance(provider, LiveProviderBase)
