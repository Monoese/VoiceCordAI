import asyncio
import json
import os
import re
from pathlib import Path
import shutil
import sys
import time
import threading

import pytest

from src.ai_services.harness import PiLaunch, PiSupervisor, pi_rpc
from src.ai_services.harness.pi_rpc import _frame
from src.ai_services.harness.pi_rpc import PiJob
from src.ai_services.harness.pi_workspace import PiWorkspace
from src.ai_services.harness.pi_projects import Project, register
from src.config.config import Config
from tests.support.projects import repository
from dataclasses import replace
from src.core.tasks import NOT_STARTED, OUTCOME_UNKNOWN
from tests.support.sessions import wait_until

pytestmark = pytest.mark.asyncio


def build(tmp_path, scenario, timeout=10, **handlers):
    log = tmp_path / "trace"
    launch = PiLaunch(
        (
            sys.executable,
            str(Path("tests/support/fake_pi.py").resolve()),
            scenario,
            str(log),
        ),
        tmp_path,
        {"PATH": os.environ["PATH"], "HOME": str(tmp_path)},
        "vendor/model",
        timeout,
    )
    # In production the board owns this lease, not the Pi process.
    workspace = PiWorkspace(tmp_path, "testjob")

    class Owner(PiSupervisor):
        async def aclose(self):
            await super().aclose()
            workspace.release()
            if workspace.root.exists():
                shutil.rmtree(workspace.root)

    runner = Owner(launch)
    req = PiJob(workspace, "do it")
    job = runner.reserve(req, can_send=lambda: True, **handlers)
    return runner, job, req, log


def check_log(caplog, stage, outcome, status):
    (line,) = [r.message for r in caplog.records if r.name == pi_rpc.__name__]
    assert re.fullmatch(
        rf"Pi stage={stage} outcome={outcome} exit_status={status} elapsed_ms=\d+", line
    )
    assert "MARKER" not in caplog.text and "do it" not in caplog.text


@pytest.mark.parametrize("scenario", ["big", "exact", "replace_answer"])
async def test_result_size_and_truncation_belong_to_the_last_answer(tmp_path, scenario):
    runner, job, _, _ = build(tmp_path, scenario)
    try:
        result = await job.run()
        assert not result.detail
        if scenario == "replace_answer":
            assert result.card_md.startswith("好了。")
        else:
            assert result.card_md == "字" * 200000
        assert result.truncated is (scenario == "big")
    finally:
        await runner.aclose()


@pytest.mark.parametrize(
    "scenario,stage,outcome,status",
    [
        ("normal", "run", "completed", 0),
        ("frames", "run", "completed", 0),
        ("handled", "prompt", "handled", 0),
        ("exit", "prompt", "eof", 2),
        ("crash", "run", "eof", 1),
    ],
)
async def test_rpc(tmp_path, scenario, stage, outcome, status, caplog):
    caplog.set_level("INFO", logger=pi_rpc.__name__)
    runner, job, req, log = build(tmp_path, scenario)
    try:
        result = await asyncio.wait_for(job.run(), 4)
        if outcome != "completed":
            assert result.detail == OUTCOME_UNKNOWN
            assert "Check before repeating" in result.card_md
            assert "Please retry" not in result.card_md
        else:
            assert not result.detail
            assert result.card_md.startswith("好了。")
            assert result.card_md.endswith("A\u2028B\u2029C")
        await job.aclose()
        assert not runner.jobs and (tmp_path / "jobs" / "testjob").exists()
        check_log(caplog, stage, outcome, status)
        assert "MARKER" not in repr(req) + repr(result)
        if scenario in {"normal", "frames"}:
            assert log.read_text().endswith("EOF\n")
    finally:
        await runner.aclose()


@pytest.mark.parametrize("error", [None, ProcessLookupError, PermissionError])
async def test_abort_ladder(tmp_path, error, monkeypatch):
    runner, job, _, log = build(tmp_path, "stubborn")
    if error:

        def fail(*args):
            raise error()

        monkeypatch.setattr(os, "killpg", fail)
    try:
        task = asyncio.create_task(job.run())
        assert await asyncio.wait_for(job.wait_streaming(), 3)
        start = time.monotonic()
        await asyncio.to_thread(job.abort_sync)
        assert not job.streaming
        await job.aclose()
        assert time.monotonic() - start < 1
        assert (await task).detail == OUTCOME_UNKNOWN
        assert "clear_queue\nabort\nTERM" in log.read_text()
    finally:
        await runner.aclose()


@pytest.mark.parametrize(
    "scenario,expected",
    [
        ("normal", "read"),
        ("reverse", "read"),
        ("delay", "read"),
        ("late", "late"),
        ("wrong_id", "unknown"),
        ("changed", "unknown"),
        ("handled", "unknown"),
        ("refused", "unknown"),
        ("abort", "unknown"),
        ("timeout", "unknown"),
        ("eof", "unknown"),
    ],
)
async def test_only_queued_and_exact_echo_mean_read(
    tmp_path, scenario, expected, monkeypatch, caplog
):
    runner, job, _, log = build(tmp_path, "steer_" + scenario)
    task = asyncio.create_task(job.run())
    try:
        assert await asyncio.wait_for(job.wait_streaming(), 3)
        if scenario == "timeout":
            monkeypatch.setattr(pi_rpc, "ACK_TIMEOUT_S", 0.1)
        change = asyncio.create_task(job.tell("Change 1 to this task:\nMARKER "))
        if scenario in ("delay", "abort"):
            await wait_until(lambda: "steer" in log.read_text())
            if scenario == "delay":
                await asyncio.sleep(0.03)
                assert not change.done()
                log.with_suffix(".release").touch()
            else:
                job.abort_sync()
        assert await asyncio.wait_for(change, 2) == expected
        if scenario == "timeout":
            job.abort_sync()
        await asyncio.wait_for(task, 3)
        assert await job.tell("after settlement") == "late"
        assert log.read_text().splitlines().count("steer") == 1
        assert "MARKER" not in caplog.text
    finally:
        await runner.aclose()
        await task


async def test_a_blocked_handler_does_not_hold_the_reader(tmp_path, caplog):
    release = asyncio.Event()
    seen = []

    async def request(tool, args):
        seen.append((tool, args))
        await release.wait()
        return "MARKER"

    runner, job, _, log = build(tmp_path, "dialogs", on_request=request)
    pending = asyncio.create_task(job.run())
    try:
        await wait_until(lambda: log.exists() and "refused" in log.read_text())
        assert seen == [("discord_ask", {"question": "Which file?"})]
        release.set()
        assert not (await asyncio.wait_for(pending, 2)).detail
        assert log.read_text().count("extension_ui_response") == 6
        assert "MARKER" not in caplog.text
    finally:
        await runner.aclose()
        await pending


@pytest.mark.parametrize("why", ["settle", "abort", "close"])
async def test_dialog_finishes_before_directory_removal(tmp_path, why):
    started, stopped = asyncio.Event(), asyncio.Event()

    async def request(tool, args):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            assert (tmp_path / "jobs/testjob").is_dir()
            stopped.set()

    runner, job, _, log = build(tmp_path, "settle", on_request=request)
    pending = asyncio.create_task(job.run())
    try:
        await asyncio.wait_for(started.wait(), 2)
        if why == "settle":
            assert await job.tell("Change 1 to this task:\nMARKER ") == "read"
        elif why == "abort":
            job.abort_sync()
        else:
            await job.aclose()
        await asyncio.wait_for(pending, 2)
        await job.aclose()
        assert stopped.is_set() and (tmp_path / "jobs/testjob").exists()
        assert "extension_ui_response" not in log.read_text()
    finally:
        await runner.aclose()


@pytest.mark.parametrize(
    "scenario", ["overflow", "duplicate", "write_failure", "refusal"]
)
async def test_dialog_failure_or_slow_refusal(tmp_path, monkeypatch, scenario, caplog):
    async def request(*_):
        await asyncio.Event().wait()

    async def drain(writer):
        if scenario == "write_failure":
            raise OSError("MARKER")
        await asyncio.Event().wait()

    runner, job, _, log = build(tmp_path, scenario, on_request=request)
    original = asyncio.StreamWriter.drain
    writes = 0

    async def delayed(writer):
        nonlocal writes
        writes += 1
        if writes == 1:
            return await original(writer)
        await drain(writer)

    monkeypatch.setattr(asyncio.StreamWriter, "drain", delayed)
    try:
        result = await asyncio.wait_for(job.run(), 3)
        if scenario == "refusal":
            # The peer settles while the refusal still waits on drain().
            assert not result.detail and writes == 2
        else:
            assert result.detail == OUTCOME_UNKNOWN
        await job.aclose()
        assert log.read_text().count("extension_ui_response") <= 1
        assert not runner.jobs and "MARKER" not in caplog.text
    finally:
        await runner.aclose()


async def test_progress_never_names_unknown_tools_or_their_arguments(tmp_path):
    seen = []
    runner, job, *_ = build(tmp_path, "progress", on_progress=seen.append)
    try:
        assert not (await job.run()).detail
        assert seen == [
            "Working",
            "Using a tool",
            *(["Reading files"] * 4),
            "Running a command",
            "Changing files",
            "Changing files",
            "Using a tool",
        ]
    finally:
        await runner.aclose()


async def test_file_is_one_bounded_regular_file_in_the_original_directory(
    tmp_path, monkeypatch
):
    runner, job, *_ = build(
        tmp_path, "settle", on_request=lambda *_: asyncio.Event().wait()
    )
    pending = asyncio.create_task(job.run())
    folder = tmp_path / "jobs/testjob/work"
    try:
        assert await asyncio.wait_for(job.wait_streaming(), 3)
        (memory,) = (folder.parent / "session").iterdir()
        (folder / "memory-link").symlink_to(memory)
        (folder / "memory-hard").hardlink_to(memory)
        outside = tmp_path / "jobs/outside"
        outside.write_bytes(b"private")
        (folder / "link").symlink_to(outside)
        other = tmp_path / "hard-target"
        other.write_bytes(b"private")
        (folder / "hard").hardlink_to(other)
        (folder / "dir").mkdir()
        os.mkfifo(folder / "fifo")
        open_file = os.open

        def checked_open(path, flags, *args, **kwargs):
            if path == "fifo":
                assert flags & os.O_NONBLOCK  # Never let a regression hang the suite.
            return open_file(path, flags, *args, **kwargs)

        monkeypatch.setattr(os, "open", checked_open)
        for name in (
            "..",
            "dir",
            "link",
            "hard",
            "fifo",
            "../outside",
            memory.name,
            f"../session/{memory.name}",
            str(memory),
            "memory-link",
            "memory-hard",
            str(outside),
            "./link",
            "a\\b",
            "a\nb",
            "absent",
            "x\x00",
        ):
            with pytest.raises((ValueError, OSError)):
                await asyncio.wait_for(job.read_file(name, 50), 1)

        data = folder / "report"
        data.write_bytes(b"123")
        assert await job.read_file("report", 3) == b"123"
        with pytest.raises(OverflowError):
            await job.read_file("report", 2)

        stat = os.fstat
        opened = []

        def grow(fd):
            info = stat(fd)
            if info.st_ino == data.stat().st_ino:
                opened.append(fd)
                data.write_bytes(b"1234")
            return info

        with monkeypatch.context() as patch:
            patch.setattr(os, "fstat", grow)
            with pytest.raises(OverflowError):
                await job.read_file("report", 3)
        with pytest.raises(OSError):
            stat(opened[0])
        original = folder.rename(tmp_path / "original")
        folder.mkdir()
        (folder / "report").write_bytes(b"wrong")
        assert await job.read_file("report", 10) == (original / "report").read_bytes()
    finally:
        await runner.aclose()
        await pending


async def test_cancel_joins_the_thread_before_closing_the_job_directory(
    tmp_path, monkeypatch
):
    entered, release = threading.Event(), threading.Event()
    directory = []
    original = os.open

    def slow(path, flags, *args, **kwargs):
        if path == "notes":
            directory.append(kwargs["dir_fd"])
            entered.set()
            assert release.wait(4)
        return original(path, flags, *args, **kwargs)

    async def read(tool, args):
        await job.read_file(args["name"], 50)
        return "Sent."

    monkeypatch.setattr(os, "open", slow)
    runner, job, _, log = build(tmp_path, "file", on_request=read)
    pending = asyncio.create_task(job.run())
    try:
        await wait_until(entered.is_set)
        closing = asyncio.create_task(runner.aclose())
        await asyncio.sleep(0.85)  # Past even the last process-group signal.
        assert not closing.done()
        assert os.path.samestat(
            os.fstat(directory[0]), (tmp_path / "jobs/testjob/work").stat()
        )
        release.set()
        await closing
        with pytest.raises(OSError):
            os.fstat(directory[0])
        assert "extension_ui_response" not in log.read_text()
        assert not runner.jobs and not (tmp_path / "jobs/testjob").exists()
    finally:
        release.set()
        await runner.aclose()
        await pending


async def test_close_wakes_a_change_waiting_for_start(tmp_path):
    runner, job, _, _ = build(tmp_path, "silent")
    change = asyncio.create_task(job.tell("queued"))
    await asyncio.sleep(0)
    assert not change.done()
    await job.aclose()
    assert await asyncio.wait_for(change, 1) == "late"
    await runner.aclose()


async def test_abort_while_encoding_steer_prevents_the_write(tmp_path, monkeypatch):
    runner, job, _, log = build(tmp_path, "steer_normal")

    def frame(data):
        if data["type"] == "steer":
            job.abort_sync()
        return _frame(data)

    monkeypatch.setattr(pi_rpc, "_frame", frame)
    task = asyncio.create_task(job.run())
    try:
        assert await asyncio.wait_for(job.wait_streaming(), 3)
        assert await job.tell("Change 1 to this task:\nMARKER ") == "late"
        await task
        await job.aclose()
        assert "steer" not in log.read_text()
    finally:
        await runner.aclose()


async def test_timeout(tmp_path, caplog):
    runner, job, *_ = build(tmp_path, "stubborn", 1)
    assert "timed out" in (await job.run()).card_md
    await runner.aclose()
    assert not runner.jobs
    check_log(caplog, "run", "timeout", -9)


async def test_cancel_spawn(tmp_path):
    runner, job, *_ = build(tmp_path, "normal")
    task = asyncio.create_task(job.run())
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await runner.aclose()
    assert not runner.jobs and not (tmp_path / "jobs" / "testjob").exists()


@pytest.mark.skipif(
    os.getenv("VCAI_REAL_PI") != "1", reason="opt-in installed Pi RPC handshake"
)
async def test_real_pi(tmp_path):
    # Never send a prompt. Isolate the profile and disable project/user extensions.
    exe = shutil.which("pi")
    assert exe
    launch = PiLaunch(
        (exe,),
        tmp_path,
        {
            "PATH": os.environ["PATH"],
            "HOME": str(tmp_path),
        },
        agent_dir=tmp_path / "agent",
        clean_context=True,
    )
    await handshake(launch)


async def handshake(launch, workspace=None):
    request = PiJob(workspace, "never sent") if workspace else None
    storage = workspace.prepare() if workspace else ("--no-session",)
    child = await asyncio.create_subprocess_exec(
        *launch.arguments(request),
        *storage,
        cwd=workspace.cwd if workspace else launch.workdir,
        env={**launch.env, "VCAI_PROJECT": "1"} if workspace else launch.env,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        async with asyncio.timeout(15):
            child.stdin.write(b'{"type":"get_state","id":"check"}\n')
            await child.stdin.drain()
            while line := await child.stdout.readline():
                item = json.loads(line)
                if item.get("id") == "check":
                    assert item["success"] and item["command"] == "get_state"
                    if workspace:
                        assert item["data"]["sessionId"] == workspace.job_id
                    break
            else:
                pytest.fail("No Pi handshake")
            await child.communicate()
            assert child.returncode == 0
    finally:
        if child.returncode is None:
            child.kill()
            await child.communicate()


@pytest.mark.skipif(
    os.getenv("VCAI_REAL_PI") != "1", reason="isolated Pi restart handshake"
)
@pytest.mark.parametrize("in_project", [False, True])
async def test_real_pi_reopen(tmp_path, in_project, monkeypatch):
    exe = shutil.which("pi")
    assert exe
    key = "0a9876543210"
    if in_project:
        repo = repository(tmp_path / "local repo")
        tmp_path = tmp_path / "host"
        tmp_path.mkdir()
        monkeypatch.setattr(Config, "PI_PROJECTS", f"app={repo}")
        Config.PROJECTS = register(tmp_path)
    launch = PiLaunch(
        (exe,),
        tmp_path,
        {"PATH": os.environ["PATH"], "HOME": str(tmp_path)},
        agent_dir=tmp_path / "agent",
        clean_context=True,
        timeout_s=15,
    )
    first = PiWorkspace(tmp_path, key)
    if in_project:
        project = Project.plan("app", tmp_path, 1, key)
        first.project = replace(project, tree="?").open(tmp_path, True)
    first.create()
    try:
        if in_project:
            await handshake(launch, first)
    finally:
        first.release()
    stamp = "2026-01-01T00:00:00.000Z"
    lines = [
        dict(type="session", version=3, id=key, timestamp=stamp, cwd=str(first.cwd)),
        dict(
            type="message",
            id="abcde123",
            parentId=None,
            timestamp=stamp,
            message=dict(
                role="user",
                content=[dict(type="text", text="offline fixture")],
                timestamp=1767225600000,
            ),
        ),
    ]
    (first.session / f"2026-01-01T00-00-00-000Z_{key}.jsonl").write_text(
        "".join(json.dumps(line) + "\n" for line in lines)
    )
    runner = PiSupervisor(launch)
    reopened = PiWorkspace(tmp_path, key, reopen=True)
    reopened.project = first.project
    checked = False

    async def refuse():
        nonlocal checked
        checked = True
        return False

    job = runner.reserve(
        PiJob(reopened, "never sent"), can_send=lambda: True, before_prompt=refuse
    )
    try:
        await job.run()
        assert checked and not job.prompted
    finally:
        await job.aclose()
        await runner.aclose()
        reopened.release()


async def test_abort_while_encoding_prevents_write(tmp_path, monkeypatch):
    runner, job, _, log = build(tmp_path, "normal")
    entered, revoked = threading.Event(), threading.Event()

    def frame(data):
        if data["type"] == "prompt":
            entered.set()
            assert revoked.wait(2)
        return _frame(data)

    def abort():
        if entered.wait(3):
            job.abort_sync()
            revoked.set()

    monkeypatch.setattr(pi_rpc, "_frame", frame)
    thread = threading.Thread(target=abort)
    thread.start()
    try:
        task = asyncio.create_task(job.run())
        assert (await task).detail == NOT_STARTED
        await job.aclose()
        assert revoked.is_set()
        writes = log.read_text().splitlines()
        assert "prompt" not in writes and "abort" in writes
    finally:
        await runner.aclose()
        thread.join()


async def test_inherited_pipe_does_not_hold_reaper(tmp_path):
    runner, job, _, log = build(tmp_path, "inherited")
    task = asyncio.create_task(job.run())
    try:
        assert await asyncio.wait_for(job.wait_streaming(), 2)
        pid = int(log.read_text().split("pid:")[1].splitlines()[0])
        job.abort_sync()
        await asyncio.wait_for(job.aclose(), 1)
        assert not runner.jobs and (tmp_path / "jobs/testjob").exists()
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
        assert (await task).detail == OUTCOME_UNKNOWN
    finally:
        await runner.aclose()


async def test_readonly_job_tree(tmp_path, monkeypatch):
    runner, job, *_ = build(tmp_path, "readonly")
    assert not (await job.run()).detail
    (tmp_path / "jobs/testjob/work/readonly").chmod(0o700)
    chmod = os.chmod

    def linux_chmod(path, mode, **kwargs):
        if not kwargs.get("follow_symlinks", True):
            raise NotImplementedError
        assert not os.path.islink(path)
        chmod(path, mode, **kwargs)

    monkeypatch.setattr(os, "chmod", linux_chmod)
    await job.aclose()
    await runner.aclose()
    assert not runner.jobs and not (tmp_path / "jobs/testjob").exists()


@pytest.mark.parametrize("abort", [False, True])
async def test_eof_grace_and_abort_preemption(tmp_path, abort):
    runner, job, _, log = build(tmp_path, "slow_eof")
    try:
        assert not (await job.run()).detail
        closing = asyncio.create_task(job.aclose())
        await wait_until(lambda: "EOF" in log.read_text(), limit_s=2)
        if abort:
            job.abort_sync()
            await asyncio.wait_for(closing, 1)
            assert "cleanup finished" not in log.read_text()
        else:
            await asyncio.wait_for(closing, 3)
            assert log.read_text().endswith("EOF\ncleanup finished\n")
        assert not runner.jobs and (tmp_path / "jobs/testjob").exists()
    finally:
        await runner.aclose()


async def test_prompt_ack_timeout_is_not_job_deadline(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(pi_rpc, "ACK_TIMEOUT_S", 0.1)
    runner, job, *_ = build(tmp_path, "silent")
    result = await job.run()
    await runner.aclose()
    assert result.detail == OUTCOME_UNKNOWN
    assert "timed out" not in result.card_md
    check_log(caplog, "prompt", "delivery_timeout", 0)


@pytest.mark.parametrize("case", ["refused", "never_sent"])
async def test_only_a_prompt_that_never_left_invites_a_retry(tmp_path, case, caplog):
    """Pi runs input extensions before it refuses, so a refusal proves nothing."""
    runner, job, req, *_ = build(tmp_path, case)
    if case == "never_sent":
        await job.aclose()
        checks = iter((True, False))  # May spawn, but no longer send the prompt.
        job = runner.reserve(req, can_send=lambda: next(checks))
    result = await asyncio.wait_for(job.run(), 5)
    await runner.aclose()
    sent = case == "refused"
    if sent:
        check_log(caplog, "prompt", "refused", 0)
    assert result.detail == (OUTCOME_UNKNOWN if sent else NOT_STARTED)
    assert ("Please retry" in result.card_md) is not sent
    assert ("may have run" in result.card_md) is sent
