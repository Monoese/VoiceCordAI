"""What the session code expects from an AI provider and its open windows."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Protocol, runtime_checkable

from src.ai_services.events import (
    AttemptCancelSignal,
    Caller,
    CloseReason,
    ContinuityPlan,
    ControlEventSink,
    ProviderCapabilities,
    ToolOutput,
    WindowCloseResult,
)
from src.audio.contracts import CallChunk, OutputPort
from src.core.tasks import TaskRequest, TaskResult, TaskUpdate, CancelCause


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

    async def close(
        self, reason: CloseReason, *, quarantine: bool = False
    ) -> WindowCloseResult:
        """Send session.close and await finalization (bounded by timeout)."""
        ...


@runtime_checkable
class ManualTurnSession(LiveWindowSession, Protocol):
    """A window whose push-to-talk owner decides when the utterance ends.

    With `capabilities.manual_turns`, a window whose owner is `manual` holds
    exactly one utterance and its answer: no server turn detection.
    Every other window detects turns on the server and may hold many.
    """

    def end_utterance(self) -> bool:
        """Ask for the answer once all pushed audio is sent. False if gated.

        Synchronous like `push`. Nothing may be pushed afterwards. The gate still
        applies: closing it before the end was sent means no answer is requested.
        """
        ...


@runtime_checkable
class SharedCallSession(LiveWindowSession, Protocol):
    """A window opened for a `SharedCall`: several people, each with a voice of their own.

    It sends a `WindowClosingEvent` in the moment it stops listening. `close()` returns
    or raises only when the connection is really gone, which the provider bounds in time.
    """

    def push(self, pcm: bytes | CallChunk) -> bool: ...

    def drop_voice_sync(self, token: int) -> None:
        """Nothing captured under this permit is sent any more. The other voices are."""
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
    ) -> bool:
        """Answer a `ToolBatchRequestedEvent`, and let the model speak about it.

        False if it will not speak: `can_publish` is also checked after the write.
        """
        ...

    def finish_client_delegation(self, delegation_id: str) -> None:
        """Nothing more follows for this delegation or tool call.

        A tool call that still has no output is then over without a result.
        """
        ...


@runtime_checkable
class ClientDelegationSession(TaskWindowSession, Protocol):
    """Its model delegates to us without calling a tool."""

    async def append_commentary(
        self, content: str, *, delegation_id: str | None, can_publish: PublishCheck
    ) -> bool: ...
    async def append_thinking(
        self, content: str, *, delegation_id: str | None, can_publish: PublishCheck
    ) -> bool: ...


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
class PendingCreates(Protocol):
    """A timed-out opening may still produce a billable connection."""

    async def wait_for_pending_creates(self, signal: AttemptCancelSignal) -> None:
        """Before a shared call opens again, wait for cleanup or cancellation."""
        ...


class LiveProvider(ABC):
    """An AI service. Disconnected, and free of charge, while no window is open."""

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
        owner: Caller,
        cancel_signal: AttemptCancelSignal,
        on_ready_check: Callable[[], bool] | None = None,
    ) -> LiveWindowSession: ...

    def suppress_callbacks(self) -> None:
        """Optionally silence callbacks before teardown."""
        return None

    async def aclose(self) -> None:
        """Optionally release client resources."""
        return None
