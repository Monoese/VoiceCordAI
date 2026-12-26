import asyncio
import json
import os
from pathlib import Path
import shutil
import sys
import time
import threading

import pytest

from src.ai_services.harness import PiLaunch, PiSupervisor, pi_rpc
from src.ai_services.harness.pi_rpc import _frame
from src.ai_services.harness.pi_rpc import PiJob
from src.core.tasks import NOT_STARTED, OUTCOME_UNKNOWN
from tests.support.sessions import wait_until

pytestmark = pytest.mark.asyncio


def build(tmp_path, scenario, timeout=10):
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
    runner = PiSupervisor(launch)
    req = PiJob("testjob", "do it")
    job = runner.reserve(req, can_send=lambda: True)
    return runner, job, req, log


@pytest.mark.parametrize("scenario", ["normal", "frames", "handled", "crash"])
async def test_rpc(tmp_path, scenario, caplog):
    runner, job, req, log = build(tmp_path, scenario)
    try:
        result = await asyncio.wait_for(job.run(), 4)
        if scenario in {"handled", "crash"}:
            assert result.status == "failed" and result.detail == OUTCOME_UNKNOWN
            assert "Check before repeating" in result.card_md
            assert "Please retry" not in result.card_md
        else:
            assert result.status == "completed"
            assert result.card_md.startswith("好了。")
            assert result.card_md.endswith("A\u2028B\u2029C")
        await job.aclose()
        assert not runner.jobs and not (tmp_path / "jobs" / "testjob").exists()
        assert "MARKER" not in caplog.text + repr(req) + repr(result)
        if result.status == "completed":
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
        await asyncio.to_thread(job.abort_sync, "user_cancel")
        assert not job.streaming
        await job.aclose()
        assert time.monotonic() - start < 1
        assert (await task).status != "completed"
        assert "clear_queue\nabort\nTERM" in log.read_text()
    finally:
        await runner.aclose()


async def test_timeout(tmp_path):
    runner, job, *_ = build(tmp_path, "stubborn", 0.2)
    assert (await job.run()).status == "timed_out"
    await runner.aclose()
    assert not runner.jobs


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
    child = await asyncio.create_subprocess_exec(
        *launch.argv,
        cwd=tmp_path,
        env=launch.env,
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
                    break
            else:
                pytest.fail("No Pi handshake")
            await child.communicate()
            assert child.returncode == 0
    finally:
        if child.returncode is None:
            child.kill()
            await child.communicate()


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
            job.abort_sync("user_cancel")
            revoked.set()

    monkeypatch.setattr(pi_rpc, "_frame", frame)
    thread = threading.Thread(target=abort)
    thread.start()
    try:
        task = asyncio.create_task(job.run())
        assert (await task).status != "completed"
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
        job.abort_sync("user_cancel")
        await asyncio.wait_for(job.aclose(), 1)
        assert not runner.jobs and not (tmp_path / "jobs/testjob").exists()
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
        assert (await task).status != "completed"
    finally:
        await runner.aclose()


async def test_readonly_job_tree(tmp_path, monkeypatch):
    runner, job, *_ = build(tmp_path, "readonly")
    assert (await job.run()).status == "completed"
    chmod = os.chmod

    def linux_chmod(path, mode, **kwargs):
        if not kwargs.get("follow_symlinks", True):
            raise NotImplementedError
        assert not os.path.islink(path)
        chmod(path, mode, **kwargs)

    monkeypatch.setattr(os, "chmod", linux_chmod)
    await job.aclose()
    assert not runner.jobs and not (tmp_path / "jobs/testjob").exists()


@pytest.mark.parametrize("abort", [False, True])
async def test_eof_grace_and_abort_preemption(tmp_path, abort):
    runner, job, _, log = build(tmp_path, "slow_eof")
    try:
        assert (await job.run()).status == "completed"
        closing = asyncio.create_task(job.aclose())
        await wait_until(lambda: "EOF" in log.read_text(), limit_s=2)
        if abort:
            job.abort_sync("session_ended")
            await asyncio.wait_for(closing, 1)
            assert "cleanup finished" not in log.read_text()
        else:
            await asyncio.wait_for(closing, 3)
            assert log.read_text().endswith("EOF\ncleanup finished\n")
        assert not runner.jobs and not (tmp_path / "jobs/testjob").exists()
    finally:
        await runner.aclose()


async def test_prompt_ack_timeout_is_not_job_deadline(tmp_path, monkeypatch):
    monkeypatch.setattr(pi_rpc, "ACK_TIMEOUT_S", 0.1)
    runner, job, *_ = build(tmp_path, "silent")
    result = await job.run()
    await runner.aclose()
    assert result.status == "failed" and result.detail == OUTCOME_UNKNOWN


@pytest.mark.parametrize("case", ["refused", "never_sent"])
async def test_only_a_prompt_that_never_left_invites_a_retry(tmp_path, case):
    """Pi runs input extensions before it refuses, so a refusal proves nothing."""
    runner, job, req, *_ = build(tmp_path, case)
    if case == "never_sent":
        await job.aclose()
        job = runner.reserve(
            req,
            can_send=lambda: True,
            can_prompt=lambda: False,
        )
    result = await asyncio.wait_for(job.run(), 5)
    await runner.aclose()
    sent = case == "refused"
    assert result.status == "failed"
    assert result.detail == (OUTCOME_UNKNOWN if sent else NOT_STARTED)
    assert ("Please retry" in result.card_md) is not sent
    assert ("may have run" in result.card_md) is sent
