"""Disposable Pi RPC jobs. All transport state belongs to one asyncio loop."""

import asyncio
import json
import os
import re
import secrets
import shutil
import signal
import threading
import time
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Literal

from src.ai_services.interface import PublishCheck
from src.config.config import Config
from src.core.tasks import (
    NOT_STARTED,
    OUTCOME_UNKNOWN,
    CancelCause,
    TaskResult,
)

MAX_RECORD = 8 * 1024 * 1024
ACK_TIMEOUT_S = 15.0
_NOT_STARTED = "The task did not start. Please retry. / 任务没有开始，请重试。"
_UNKNOWN = (
    "The task may have run, fully or partly. Check before repeating it. / "
    "任务可能已经执行了全部或一部分，重试前请先检查。"
)


def _remove_job(path: Path) -> None:
    try:
        shutil.rmtree(path)
    except PermissionError:
        # Restore directory access only inside this disposable tree. Never
        # follow a symlink left behind by a tool into the host filesystem.
        if path.is_symlink():
            raise
        os.chmod(path, 0o700)
        for root, dirs, _ in os.walk(path):
            for name in dirs:
                directory = Path(root, name)
                if not directory.is_symlink():
                    os.chmod(directory, 0o700)
        shutil.rmtree(path)


@dataclass(frozen=True, slots=True)
class PiLaunch:
    command: tuple[str, ...] = field(repr=False)
    workdir: Path = field(repr=False)
    env: Mapping[str, str] = field(repr=False)
    model: str = field(default="", repr=False)
    timeout_s: float = 1800
    agent_dir: Path | None = field(default=None, repr=False)
    clean_context: bool = False

    @classmethod
    def from_config(cls) -> "PiLaunch":
        exe, cwd = Config.resolve_pi_launch()
        return cls(
            (str(exe),),
            cwd,
            MappingProxyType(Config.pi_child_env()),
            Config.PI_MODEL,
            Config.PI_JOB_TIMEOUT_S,
            Config.resolve_pi_agent_dir(),
            Config.PI_CLEAN_CONTEXT,
        )

    @property
    def argv(self) -> tuple[str, ...]:
        model = ("--model", self.model) if self.model else ()
        profile = ("--agent-dir", str(self.agent_dir)) if self.agent_dir else ()
        isolation = (
            (
                "--no-extensions",
                "--no-skills",
                "--no-prompt-templates",
                "--no-context-files",
                "--no-mcp",
            )
            if self.clean_context
            else ()
        )
        return (
            *self.command,
            "--mode",
            "rpc",
            "--no-session",
            "--offline",
            "--no-approve",
            "--append-system-prompt",
            "In the language of the request, write a plain-text result with one or two short "
            "sentences suitable for reading aloud in the first paragraph, followed by details; "
            "never reveal credentials.",
            *profile,
            *isolation,
            *model,
        )

    def create_job_dir(self, job_id: str) -> Path:
        if not re.fullmatch("[a-zA-Z0-9_-]{1,64}", job_id):
            raise ValueError("Invalid job id")
        jobs = self.workdir / "jobs"
        jobs.mkdir(mode=0o700, exist_ok=True)
        if (
            jobs.is_symlink()
            or jobs.stat().st_uid != os.getuid()
            or jobs.stat().st_mode & 0o077
            or os.path.lexists(jobs / ".env")
        ):
            raise PermissionError
        path = jobs / job_id
        path.mkdir(mode=0o700)
        return path


@dataclass(frozen=True, slots=True)
class PiJob:
    """The complete prompt shown for approval."""

    job_id: str
    text: str = field(repr=False)


class PiSupervisor:
    def __init__(self, launch: PiLaunch):
        self.launch = launch
        self.jobs: set[PiProcess] = set()
        self.closed = False

    def reserve(
        self,
        request: PiJob,
        *,
        can_send: PublishCheck,
        can_prompt: PublishCheck | None = None,
    ) -> "PiProcess":
        if self.closed or any(j.job_id == request.job_id for j in self.jobs):
            raise RuntimeError("Job unavailable")
        job = PiProcess(self.launch, request, can_send, self.jobs.discard, can_prompt)
        self.jobs.add(job)
        return job

    async def aclose(self) -> None:
        self.closed = True
        for job in self.jobs:
            job.abort_sync("session_ended")
        await asyncio.gather(*(job.aclose() for job in self.jobs))


def _frame(data: dict) -> bytes:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode() + b"\n"


def _text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, list):
        return ""
    return "\n".join(
        p["text"]
        for p in content
        if isinstance(p, dict)
        and p.get("type") == "text"
        and isinstance(p.get("text"), str)
    ).strip()


class PiProcess:
    """run returns at settlement; aclose owns EOF, escalation and reaping."""

    def __init__(
        self,
        launch: PiLaunch,
        req: PiJob,
        can_send: PublishCheck,
        release: Callable[["PiProcess"], None],
        can_prompt: PublishCheck | None,
    ):
        self.job_id = req.job_id
        self.request = req
        self.launch = launch
        self._release = release
        self._can_send = can_send
        self._can_prompt = can_prompt
        self._loop = asyncio.get_running_loop()
        self._enqueue = threading.Lock()
        self._aborted = threading.Event()
        self._ready = asyncio.Event()
        self._transport: asyncio.SubprocessTransport | None = None
        self._abort_at = 0.0
        self._started = False
        self._accepted = False
        self._sent = False  # The prompt may have reached Pi, so it may have acted.
        self._settled = False
        self._ok = False
        self._answer = ""
        self._prompt_id = secrets.token_hex(16)
        self._ack = self._loop.create_future()
        self._done = asyncio.Event()
        self._spawn: asyncio.Task[None] | None = None
        self._reaper: asyncio.Task[None] | None = None
        self._killer: asyncio.Task[None] | None = None
        self._readers: list[asyncio.Task[None]] = []
        self._child: asyncio.subprocess.Process | None = None
        self._cwd: Path | None = None

    @property
    def streaming(self) -> bool:
        return (
            self._started
            and self._accepted
            and not self._done.is_set()
            and not self._aborted.is_set()
        )

    async def wait_streaming(self) -> bool:
        await self._ready.wait()
        return self.streaming

    async def _start(self) -> None:
        self._cwd = await asyncio.to_thread(self.launch.create_job_dir, self.job_id)
        if self._aborted.is_set() or not self._can_send():
            return
        # Retain public pipe transports: a detached descendant can keep the
        # other ends open long after the OS has reaped the leader.
        transport, protocol = await self._loop.subprocess_exec(
            lambda: asyncio.subprocess.SubprocessStreamProtocol(
                limit=65536, loop=self._loop
            ),
            *self.launch.argv,
            env=self.launch.env,
            cwd=self._cwd,
            start_new_session=True,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        self._transport = transport
        child = self._child = asyncio.subprocess.Process(
            transport, protocol, self._loop
        )
        assert child.stdout and child.stderr
        self._readers = [
            asyncio.create_task(self._read(child.stdout)),
            asyncio.create_task(self._discard(child.stderr)),
        ]
        if self._aborted.is_set():
            self._abort()

    async def _discard(self, stream: asyncio.StreamReader) -> None:
        while await stream.read(65536):
            pass

    async def _records(self, stream: asyncio.StreamReader) -> AsyncIterator[bytearray]:
        # JSON strings may contain U+2028/U+2029. Only a literal LF ends a record.
        buf = bytearray()
        discard = False
        while chunk := await stream.read(65536):
            parts = chunk.split(b"\n")
            for i, part in enumerate(parts):
                if not discard and len(buf) + len(part) > MAX_RECORD:
                    discard = True
                    buf.clear()
                if not discard:
                    buf.extend(part)
                if i < len(parts) - 1:
                    if buf:
                        yield buf.removesuffix(b"\r")
                        buf.clear()
                    discard = False

    async def _read(self, stream: asyncio.StreamReader) -> None:
        try:
            async for line in self._records(stream):
                if self._aborted.is_set():
                    continue
                data = (
                    await asyncio.to_thread(json.loads, line)
                    if len(line) > 65536
                    else json.loads(line)
                )
                if isinstance(data, dict):
                    await self._event(data)
                    if self.streaming or self._done.is_set():
                        self._ready.set()
        except (KeyError, ValueError, TypeError, RecursionError, OSError):
            self.abort_sync("runner_lost")
        finally:
            self._done.set()
            self._ready.set()
            self._fail_pending()

    def _fail_pending(self) -> None:
        if not self._ack.done():
            self._ack.set_result(False)

    async def _write(self, data: dict) -> None:
        payload = _frame(data)
        child = self._child
        if not child or not child.stdin or not self._can_send():
            raise BrokenPipeError
        if data["type"] == "prompt" and self._can_prompt and not self._can_prompt():
            raise BrokenPipeError
        with self._enqueue:
            if self._aborted.is_set():
                raise BrokenPipeError
            if data["type"] == "prompt":
                self._sent = True
            child.stdin.write(payload)
        async with asyncio.timeout(1):
            await child.stdin.drain()

    async def _prompt(self) -> bool:
        try:
            await self._write(
                {"type": "prompt", "id": self._prompt_id, "message": self.request.text}
            )
            async with asyncio.timeout(ACK_TIMEOUT_S):
                return await self._ack
        except TimeoutError:
            return False  # RPC delivery timeout, not the outer job deadline.

    async def _event(self, data: dict) -> None:
        kind = data.get("type")
        if kind == "response":
            if (
                data.get("command") == "prompt"
                and data.get("id") == self._prompt_id
                and not self._ack.done()
            ):
                result = data.get("data")
                self._accepted = (
                    data.get("success") is True
                    and isinstance(result, dict)
                    and result.get("disposition") == "started"
                )
                self._ack.set_result(self._accepted)
            return
        if self._settled:
            return
        match kind:
            case "extension_ui_request" if data.get("method") in (
                "select",
                "confirm",
                "input",
                "editor",
            ):
                await self._write(
                    {
                        "type": "extension_ui_response",
                        "id": data["id"],
                        "cancelled": True,
                    }
                )
            case "agent_start":
                self._started = True
                self._answer = ""
            case "auto_retry_start":
                self._answer = ""
            case "message_end":
                message = data.get("message")
                if isinstance(message, dict):
                    if message.get("role") == "user":
                        self._answer = ""
                    elif message.get("role") == "assistant":
                        self._answer = (
                            _text(message)[:12000]
                            if message.get("stopReason") == "stop"
                            else ""
                        )
            case "agent_settled":
                self._settled = True
                self._ok = data.get("aborted") is False
                self._done.set()

    async def run(self) -> TaskResult:
        if self._spawn or self._reaper:
            raise RuntimeError("Job already consumed")
        if self._aborted.is_set():
            return TaskResult(self.job_id, "cancelled", "", detail=NOT_STARTED)
        self._spawn = asyncio.create_task(self._start())
        try:
            async with asyncio.timeout(self.launch.timeout_s):
                await asyncio.shield(self._spawn)
                if not self._aborted.is_set() and await self._prompt():
                    await self._done.wait()
                    if (
                        self._settled
                        and self._started
                        and self._ok
                        and self._answer
                        and not self._aborted.is_set()
                    ):
                        return TaskResult(
                            self.job_id,
                            "completed",
                            self._answer,
                        )
        except asyncio.CancelledError:
            self.abort_sync("runner_lost")
            await self.aclose()
            raise
        except TimeoutError:
            self.abort_sync("timeout")
            return self._unfinished("timed_out")
        except (OSError, ValueError):
            pass
        if not self._settled:
            self.abort_sync("runner_lost")
        return self._unfinished("failed")

    def _unfinished(self, status: Literal["failed", "timed_out"]) -> TaskResult:
        text = _UNKNOWN if self._sent else _NOT_STARTED
        if status == "timed_out":
            text = f"Task timed out. / 任务超时。\n{text}"
        return TaskResult(
            self.job_id,
            status,
            text,
            detail=OUTCOME_UNKNOWN if self._sent else NOT_STARTED,
        )

    def abort_sync(self, cause: CancelCause) -> None:
        with self._enqueue:
            if self._aborted.is_set():
                return
            self._abort_at = time.monotonic()
            self._aborted.set()
        self._loop.call_soon_threadsafe(self._abort)

    def _abort(self) -> None:
        self._fail_pending()
        self._done.set()
        self._ready.set()
        child = self._child
        if child and not self._killer and not (self._reaper and self._reaper.done()):
            if child.stdin and not child.stdin.is_closing():
                try:
                    child.stdin.write(
                        b"".join(
                            _frame({"type": t, "id": secrets.token_hex(16)})
                            for t in ("clear_queue", "abort")
                        )
                    )
                except OSError:
                    pass
            self._killer = asyncio.create_task(self._escalate(child))

    @staticmethod
    def _signal(child: asyncio.subprocess.Process, sig: signal.Signals) -> None:
        if child.pid <= 1 or child.pid == os.getpgrp():
            return
        try:
            os.killpg(child.pid, sig)
        except (ProcessLookupError, PermissionError):
            if child.returncode is None:
                try:
                    child.send_signal(sig)
                except (ProcessLookupError, PermissionError):
                    pass

    async def _escalate(self, child: asyncio.subprocess.Process) -> None:
        for offset, sig in ((0.3, signal.SIGTERM), (0.7, signal.SIGKILL)):
            await asyncio.sleep(max(0, self._abort_at + offset - time.monotonic()))
            self._signal(child, sig)
            if child.stdin and not child.stdin.is_closing():
                child.stdin.transport.abort()

    async def _cleanup(self) -> None:
        try:
            if self._spawn:
                await asyncio.gather(self._spawn, return_exceptions=True)
            child = self._child
            if child:
                if self._aborted.is_set():
                    self._abort()
                elif child.stdin:
                    child.stdin.close()
                # Process.wait() already in progress may wait for every pipe's
                # EOF. Observe the child watcher's returncode instead.
                deadline = self._loop.time() + 5.0
                while child.returncode is None and not self._aborted.is_set():
                    if self._loop.time() >= deadline:
                        self.abort_sync("runner_lost")
                        self._abort()
                        break
                    await asyncio.sleep(0.01)
                if self._killer:
                    await self._killer
                assert self._transport
                for fd in (1, 2):
                    if pipe := self._transport.get_pipe_transport(fd):
                        pipe.close()
                if child.stdin and not child.stdin.is_closing():
                    child.stdin.transport.abort()
                for reader in self._readers:
                    reader.cancel()
                self._transport.close()
                async with asyncio.timeout(1):
                    await asyncio.gather(*self._readers, return_exceptions=True)
                    await child.wait()
                    if child.stdin:
                        await asyncio.gather(
                            child.stdin.wait_closed(), return_exceptions=True
                        )
        finally:
            try:
                if self._cwd:
                    await asyncio.to_thread(_remove_job, self._cwd)
            finally:
                self._release(self)

    async def aclose(self) -> None:
        if not self._reaper:
            self._reaper = asyncio.create_task(self._cleanup())
        await asyncio.shield(self._reaper)
