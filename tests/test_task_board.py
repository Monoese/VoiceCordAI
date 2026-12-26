"""One session's tasks. No voice connection or provider is needed."""

import asyncio
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from src.ai_services.harness import PiLaunch, PiSupervisor
from src.bot.session import task_board
from src.bot.session.task_board import TaskBoard
from src.config.config import Config
from src.core.tasks import OUTCOME_UNKNOWN, TaskResult
from src.exceptions import ConfigurationError
from tests.support.fake_runner import FakeRunner
from tests.support.sessions import Click, make_session, wait_until


pytestmark = pytest.mark.asyncio
FAKE_PI = Path(__file__).with_name("support") / "fake_pi.py"
OWNER = SimpleNamespace(id=99, roles=[])
FRIEND = SimpleNamespace(id=42, roles=[SimpleNamespace(id=7)])
OTHER = SimpleNamespace(id=13, roles=[])


async def test_approval_setting(monkeypatch):
    assert Config.TASK_APPROVAL == "off"
    monkeypatch.setattr(Config, "TASK_APPROVAL", "owner")
    Config.validate()
    monkeypatch.setattr(Config, "TASK_APPROVAL", "unknown")
    with pytest.raises(ConfigurationError, match="TASK_APPROVAL"):
        Config.validate()


class Room:
    def __init__(self, deps):
        self.deps = deps
        self.channel = SimpleNamespace(id=7, send=AsyncMock(side_effect=self.post))
        deps.ui.standby_message = SimpleNamespace(channel=self.channel)
        self.cards = []
        self.runner = FakeRunner()
        self.results = []
        self.board = TaskBoard(deps, self.runner, owner_id=OWNER.id)

    async def post(self, content, *, view, allowed_mentions, suppress_embeds):
        assert not allowed_mentions.everyone and not allowed_mentions.users
        assert not allowed_mentions.roles and suppress_embeds
        msg = SimpleNamespace(
            id=100 + len(self.cards), channel=self.channel, content=content, view=view
        )

        async def edit(*, content, view, **kwargs):
            msg.content, msg.view = content, view
            return msg

        msg.edit = AsyncMock(side_effect=edit)
        self.cards.append(msg)
        return msg

    def submit(self, text="Count the files", call_id="a", fresh=True):
        return self.board.submit(
            call_id,
            text,
            fresh_speech=fresh,
            on_result=lambda job_id, result: self.results.append((job_id, result)),
        )

    async def card(self, index=0):
        await wait_until(lambda: len(self.cards) > index)
        return self.cards[index]


@pytest_asyncio.fixture
async def room(monkeypatch):
    monkeypatch.setattr(Config, "ALLOWED_ROLE_IDS", frozenset({7}))
    monkeypatch.setattr(Config, "PI_MAX_JOBS_PER_GUILD", 3)
    r = Room((await make_session()).deps)
    try:
        yield r
    finally:
        for job in r.runner.jobs:
            job.close_allowed.set()
        await r.board.aclose()


def click(msg, who=OWNER):
    c = Click(who)
    c.guild_id, c.channel_id, c.message = 1, 7, msg
    return c


async def test_open_role_only_posts_before_running_and_reports_once(room):
    text = "Count *these* files\n<@123> @everyone " + "😀" * 800
    gate = asyncio.Event()

    async def slow_post(*args, **kwargs):
        await gate.wait()
        return await room.post(*args, **kwargs)

    room.channel.send.side_effect = slow_post
    reply = room.submit(text)
    assert "Accepted" in reply
    await wait_until(lambda: room.channel.send.called)
    assert not room.runner.jobs
    gate.set()
    job = await room.runner.started()
    msg = await room.card()
    assert job.request.text == text and text in msg.content
    assert job.job_id in msg.content and job.job_id in reply
    assert [b.label for b in msg.view.children] == ["Cancel"]
    job.result = TaskResult(job.job_id, "completed", None, "Count: 2. token=private")
    job.finish()
    await room.board.wait_settled()
    assert job.closed and msg.view is None
    assert "Count: 2" in msg.content and "private" not in msg.content
    assert room.results == [(job.job_id, "Count: 2. [redacted]")]


@pytest.mark.parametrize("problem", ["empty", "owner", "runner", "setting"])
async def test_unavailable_never_opens(room, problem, monkeypatch):
    monkeypatch.setattr(Config, "TASK_APPROVAL", "owner")
    if problem == "empty":
        monkeypatch.setattr(Config, "ALLOWED_ROLE_IDS", frozenset())
    if problem == "setting":
        monkeypatch.setattr(Config, "TASK_APPROVAL", "other")
    runner = None if problem == "runner" else room.runner
    owner = None if problem == "owner" else OWNER.id
    board = TaskBoard(room.deps, runner, owner_id=owner)
    assert "unavailable" in board.submit("a", "go", fresh_speech=True)
    await board.aclose()
    assert not room.cards and not room.runner.jobs


@pytest.mark.parametrize(
    "text,reason",
    [
        ("😀" * 1000, "long"),
        ("x" * 2000, "long"),
        ("token=private", "secret"),
        ("Use sk-private", "secret"),
        ("Use configured-key", "secret"),
        ("jump\u202e left", "display"),
        ("hide\u200b this", "display"),
        ("close ``` early", "display"),
        ("   ", "empty"),
    ],
)
async def test_only_whole_visible_requests(room, text, reason, monkeypatch):
    monkeypatch.setattr(Config, "OPENAI_API_KEY", "configured-key")
    assert reason in room.submit(text)
    assert not room.cards and not room.runner.jobs


@pytest.mark.parametrize("failure", [OSError, TimeoutError, "altered"])
async def test_post_failure_is_final(room, failure, caplog):
    async def fail(*args, **kwargs):
        if failure == "altered":
            card = await room.post(*args, **kwargs)
            card.content = "Something else"
            return card
        raise failure("private error")

    room.channel.send.side_effect = fail
    room.submit()
    await room.board.wait_settled()
    assert not room.runner.jobs
    assert "not start" in room.results[0][1]
    assert "private error" not in caplog.text


@pytest.fixture
def approval(monkeypatch):
    monkeypatch.setattr(Config, "TASK_APPROVAL", "owner")


@pytest.mark.parametrize(
    "first,second", [("Run", "Run"), ("Run", "Reject"), ("Reject", "Run")]
)
async def test_one_decision_before_discord_answers(room, approval, first, second):
    assert "approval" in room.submit()
    msg = await room.card()
    initial = msg.view
    assert room.board.running_count == 0
    await room.board.wait_idle()
    assert not room.runner.jobs
    a, b = click(msg), click(msg)
    gate = asyncio.Event()

    async def slow_ack(*args, **kwargs):
        await gate.wait()

    a.response.send_message.side_effect = a.response.defer.side_effect = slow_ack
    buttons = {button.label: button for button in initial.children}
    task = asyncio.create_task(buttons[first].callback(a))
    await asyncio.sleep(0)
    assert not task.done()
    await buttons[second].callback(b)
    assert "Approved" not in b.answer and "Rejected" not in b.answer
    gate.set()
    await task
    if first == "Run":
        job = await room.runner.started()
        assert room.board.running_count == 1 and not job.abort
        assert len(room.runner.jobs) == 1 and job.request.text in msg.content
        job.finish()
    await room.board.wait_settled()
    assert len(room.runner.jobs) == int(first == "Run")
    assert initial.is_finished() and msg.view is None
    assert ("Rejected" if first == "Reject" else "Done") in msg.content


async def test_only_owner_on_the_exact_card_can_decide(room, approval):
    room.submit()
    msg = await room.card()
    for action in ("Run", "Reject"):
        for field in ("user", "guild_id", "channel_id", "message", "content"):
            c = click(msg)
            if field == "user":
                c.user = FRIEND
            elif field == "message":
                c.message = SimpleNamespace(id=0, content=msg.content)
            elif field == "content":
                c.message = SimpleNamespace(id=msg.id, content="other")
            else:
                setattr(c, field, 0)
            await c.press(msg, action)
            assert (
                "Only the bot owner" if field == "user" else "no longer active"
            ) in c.answer
    assert not room.runner.jobs and room.board.running_count == 0
    await click(msg).press(msg, "Run")
    (await room.runner.started()).finish()


async def test_expired_approval_cannot_run(room, approval, monkeypatch):
    monkeypatch.setattr(task_board, "APPROVAL_SECONDS", 0.2)
    room.submit()
    msg = await room.card()
    run = next(b for b in msg.view.children if b.label == "Run")
    await room.board.wait_settled()
    assert "expired" in msg.content and msg.view is None
    await run.callback(click(msg))
    assert not room.runner.jobs


@pytest.mark.parametrize("via", ["button", "id"])
async def test_cancel_during_start_obeys_access_and_waits_for_reaping(room, via):
    room.runner.configure = lambda job: job.start.clear()
    room.submit()
    msg = await room.card()
    job = room.runner.jobs[0]
    await job.spawned.wait()
    job.close_allowed.clear()
    assert not room.board.cancel(job.job_id, OTHER)
    await click(msg, OTHER).press(msg, "Cancel")
    assert not job.abort
    if via == "id":
        assert room.board.cancel(job.job_id, FRIEND)
    else:
        await click(msg, FRIEND).press(msg, "Cancel")
    assert job.abort and not job.can_send()
    await wait_until(job.closing.is_set)
    assert room.board.running_count == 1
    job.close_allowed.set()
    await room.board.wait_idle()
    assert job.closed and room.board.running_count == 0
    await room.board.wait_settled()
    assert "Cancelled" in msg.content


@pytest.mark.parametrize("mode", ["off", "owner"])
async def test_last_slot_is_taken_before_posting(room, monkeypatch, mode):
    monkeypatch.setattr(Config, "TASK_APPROVAL", mode)
    monkeypatch.setattr(Config, "PI_MAX_JOBS_PER_GUILD", 1)
    room.submit()
    assert "Too many" in room.submit("other", "b")
    msg = await room.card()
    if mode == "owner":
        await click(msg).press(msg, "Run")
    job = await room.runner.started()
    assert "Too many" in room.submit("third", "c")
    assert len(room.runner.jobs) == len(room.cards) == 1
    job.finish()


async def test_an_expired_click_cannot_beat_a_late_timer(room, approval, monkeypatch):
    monkeypatch.setattr(task_board, "monotonic", lambda: 0)
    room.submit()
    msg = await room.card()
    monkeypatch.setattr(
        task_board, "monotonic", lambda: task_board.APPROVAL_SECONDS + 1
    )
    c = click(msg)
    await c.press(msg, "Run")
    assert "No longer" in c.answer
    await click(msg, FRIEND).press(msg, "Cancel")
    await room.board.wait_settled()
    assert not room.runner.jobs and "Cancelled" in msg.content


async def test_result_survives_a_failed_card_edit(room):
    room.submit()
    msg = await room.card()
    msg.edit.side_effect = OSError("private")
    job = await room.runner.started()
    job.finish()
    await room.board.wait_settled()
    assert msg.edit.await_count == 2
    assert room.results == [(job.job_id, "Done")]
    await wait_until(lambda: room.deps.notices.send_notice.called)
    assert job.job_id in room.deps.notices.send_notice.call_args.args[0]


async def test_approval_edit_failure_leaves_a_result_and_no_process(room, approval):
    room.submit()
    msg = await room.card()
    edit = msg.edit.side_effect

    async def failed_approval(**kwargs):
        msg.edit.side_effect = edit
        raise TimeoutError

    msg.edit.side_effect = failed_approval
    await click(msg).press(msg, "Run")
    await room.board.wait_settled()
    assert not room.runner.jobs and msg.view is None
    assert "not start" in msg.content


async def test_first_job_finishing_does_not_signal_an_empty_room(room):
    room.submit()
    first = await room.runner.started()
    room.submit("Other", "b")
    await wait_until(lambda: len(room.runner.jobs) == 2)
    idle = asyncio.create_task(room.board.wait_idle())
    first.finish()
    await wait_until(lambda: first.closed)
    assert not idle.done() and room.board.running_count == 1
    room.runner.jobs[1].finish()
    await idle
    assert room.board.running_count == 0


async def test_disconnect_fences_pending_starting_and_running(room, approval):
    for key in "abc":
        room.submit(key, key)
    pending = await room.card(2)
    await click(room.cards[0]).press(room.cards[0], "Run")
    running = await room.runner.started()
    room.runner.configure = lambda job: job.start.clear()
    await click(room.cards[1]).press(room.cards[1], "Run")
    await wait_until(lambda: len(room.runner.jobs) == 2)
    starting = room.runner.jobs[1]
    await starting.spawned.wait()
    run = next(b for b in pending.view.children if b.label == "Run")
    room.board.close_sync()
    assert running.abort and starting.abort
    await run.callback(click(pending))
    assert "unavailable" in room.submit("other", "d")
    await room.board.aclose()
    assert len(room.runner.jobs) == 2 and starting.closed and running.closed
    assert all(msg.view is None for msg in room.cards)
    assert len(room.results) == 3


async def test_disconnect_during_post_cannot_launch(room):
    gate = asyncio.Event()

    async def post(*args, **kwargs):
        await gate.wait()
        return await room.post(*args, **kwargs)

    room.channel.send.side_effect = post
    room.submit()
    await wait_until(lambda: room.channel.send.called)
    room.board.close_sync()
    gate.set()
    await room.board.aclose()
    assert not room.runner.jobs and room.cards[0].view is None


async def test_repeats_across_calls_and_fresh_input(room, approval, monkeypatch):
    now = 20.0
    monkeypatch.setattr(task_board, "monotonic", lambda: now)
    room.submit()
    assert "Already" in room.submit("Other", "a")
    assert "Already" in room.submit("Count the files", "b")
    assert "speech" in room.submit("Other", "c", fresh=False)
    assert "approval" in room.submit("Other", "d")
    msg = await room.card()
    await click(msg).press(msg, "Run")
    first = await room.runner.started()
    now += 70
    assert "Already" in room.submit("Count the files", "e")
    first.finish()
    await room.board.wait_idle()
    now += 59
    assert "Already" in room.submit("Count the files", "f")
    now += 2
    assert "Already" in room.submit("Different", "a")
    assert "speech" in room.submit("Count the files", "g", fresh=False)
    assert "approval" in room.submit("Count the files", "h")


async def test_uncertain_work_is_not_repeated_after_the_minute(room, monkeypatch):
    now = 20.0
    monkeypatch.setattr(task_board, "monotonic", lambda: now)
    room.submit()
    job = await room.runner.started()
    job.result = TaskResult(
        job.job_id, "timed_out", None, "May have run", OUTCOME_UNKNOWN
    )
    job.finish()
    await room.board.wait_settled()
    now += 61
    assert "Already" in room.submit(call_id="b")
    assert "May have run" in room.cards[0].content
    assert len(room.runner.jobs) == 1


@pytest.mark.parametrize("case", ["normal", "silent", "cancel"])
async def test_exact_prompt_and_real_process_cleanup(room, tmp_path, case, monkeypatch):
    trace = tmp_path / "trace"
    command = (
        sys.executable,
        str(FAKE_PI),
        "board_" + case,
        str(trace),
    )
    runner = PiSupervisor(PiLaunch(command, tmp_path, {}, "vendor/model", 1.5))
    board = TaskBoard(room.deps, runner, owner_id=None)
    entered, release = threading.Event(), threading.Event()
    create = PiLaunch.create_job_dir

    def stall(launch, job_id):
        entered.set()
        assert release.wait(4)
        return create(launch, job_id)

    if case == "cancel":
        monkeypatch.setattr(PiLaunch, "create_job_dir", stall)
    try:
        text = "Count the files\n*literally*"
        board.submit("a", text, fresh_speech=True)
        msg = await room.card()
        if case == "cancel":
            await wait_until(entered.is_set)
            await click(msg, FRIEND).press(msg, "Cancel")
            release.set()
        await board.wait_settled()
        if case == "cancel":
            assert not trace.exists() and "Cancelled" in msg.content
        else:
            assert trace.read_text().splitlines().count("prompt") == 1
            assert ("timed out" if case == "silent" else "好了") in msg.content
        assert not runner.jobs and not list((tmp_path / "jobs").iterdir())
    finally:
        release.set()
        await board.aclose()
