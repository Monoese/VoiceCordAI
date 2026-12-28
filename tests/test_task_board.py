"""One session's tasks. No voice connection or provider is needed."""

import asyncio
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import discord
import pytest
import pytest_asyncio

from src.ai_services.harness import PiLaunch, PiSupervisor
from src.bot.session import task_board
from src.bot.session.task_board import TaskBoard
from src.config.config import Config
from src.core.tasks import (
    NOT_STARTED,
    OUTCOME_UNKNOWN,
    RESULT_LINE_BYTES,
    TaskResult,
)
from src.exceptions import ConfigurationError
from tests.support.discord_payload import check_payload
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
        deps.ui.standby_message = SimpleNamespace(
            channel=self.channel, delete=AsyncMock()
        )
        self.cards = []
        self.runner = FakeRunner()
        self.board = TaskBoard(deps, self.runner, owner_id=OWNER.id)

    async def post(self, content, *, view, allowed_mentions, suppress_embeds):
        check_payload(content, view=view, allowed_mentions=allowed_mentions)
        assert not allowed_mentions.everyone
        assert "Later models may see the summary." in content
        assert len(content.encode("utf-16-le")) <= 4000
        if "Approve?" in content:
            assert [user.id for user in allowed_mentions.users] == [OWNER.id]
            assert f"<@{OWNER.id}>" in content
        else:
            assert not allowed_mentions.users
        assert not allowed_mentions.roles and suppress_embeds
        msg = SimpleNamespace(
            id=100 + len(self.cards), channel=self.channel, content=content, view=view
        )

        async def edit(*, content, view, **kwargs):
            check_payload(content, view=view, **kwargs)
            msg.content, msg.view = content, view
            return msg

        msg.edit = AsyncMock(side_effect=edit)
        self.cards.append(msg)
        return msg

    @property
    def results(self):
        return [
            line.text
            for line in self.deps.memory.current.lines
            if line.text.startswith("Result of task ")
        ]

    def submit(self, text="Count the files", call_id="a", fresh=True):
        return self.board.submit(
            call_id,
            text,
            fresh_speech=fresh,
        )[1]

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


async def test_start_live_mode_connects_pi_then_cloud_stops_new_admissions(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(Config, "ALLOWED_USER_IDS", frozenset({42}))
    session = await make_session()
    room = Room(session.deps)
    coord = session.ai_coordinator
    trace = tmp_path / "trace"
    coord.active_pi_launch = PiLaunch(
        (sys.executable, str(FAKE_PI), "board_normal", str(trace)),
        tmp_path,
        {},
        "vendor/model",
    )
    try:
        assert await session.live.start_live_mode(coord.active_ai_service_manager)
        assert session.board.submit(
            "a", "Count the files\n*literally*", fresh_speech=True
        )[0]
        await session.board.wait_settled()
        assert "好了" in room.cards[0].content
        await session.live.teardown_live_mode()
        coord.active_pi_launch = None
        assert await session.live.start_live_mode(coord.active_ai_service_manager)
        assert (
            "unavailable"
            in session.board.submit("b", "Another task", fresh_speech=True)[1]
        )
        assert len(room.cards) == 1
    finally:
        await session.cleanup()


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
    assert "Task 1" in msg.content and "Task 1" in reply
    assert "Working" in msg.content and job.job_id not in msg.content + reply
    assert [b.label for b in msg.view.children] == ["Cancel"]
    job.result = TaskResult(job.job_id, "Count: 2. token=private")
    job.finish()
    await room.board.wait_settled()
    assert job.closed and msg.view is None
    assert "Count: 2" in msg.content and "private" not in msg.content
    assert room.results == [
        'Result of task 1 ("Count *these* files"): Count: 2. [redacted]'
    ]
    assert "Count *these* files" in msg.content and "@everyone" not in msg.content


@pytest.mark.parametrize("problem", ["empty", "owner", "runner"])
async def test_unavailable_never_opens(room, problem, monkeypatch):
    monkeypatch.setattr(Config, "TASK_APPROVAL", "owner")
    if problem == "empty":
        monkeypatch.setattr(Config, "ALLOWED_ROLE_IDS", frozenset())
    runner = None if problem == "runner" else room.runner
    owner = None if problem == "owner" else OWNER.id
    board = TaskBoard(room.deps, runner, owner_id=owner)
    accepted, reply = board.submit("a", "go", fresh_speech=True)
    assert not accepted and "unavailable" in reply
    await board.aclose()
    assert not room.cards and not room.runner.jobs


@pytest.mark.parametrize(
    "text,reason",
    [
        ("😀" * 1000, "1,900"),
        ("x" * 2000, "1,900"),
        ("Use sk-" + "a" * 16, "password or key"),
        ("Use bearer " + "b" * 24, "password or key"),
        ("Use configured-key", "password or key"),
        ("password: abcdefghijklmnopqrstuvwxyz", "password or key"),
        ("passwd=abcdefghijklmnopqrstuvwxyz", "password or key"),
        ("aws_secret_key=abcdefghijklmnopqrstuvwxyz", "password or key"),
        ("jump\u202e left", "hidden"),
        ("hide\u200b this", "hidden"),
        ("close ``` early", "code fences"),
        ("/review please", "Pi command"),
        (" /skill:name text", "Pi command"),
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
    assert "not start" in room.results[0]
    assert "private error" not in caplog.text
    if failure != "altered":
        await wait_until(lambda: room.deps.notices.send_notice.called)
        assert "No card" in room.deps.notices.send_notice.call_args.args[0]
    room.channel.send.side_effect = room.post
    assert "Accepted" in room.submit(call_id="b")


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
    assert f"<@{OWNER.id}>" in msg.content and "15 min" in msg.content
    assert not room.deps.memory.current.lines
    assert room.board.running_count == 0
    await room.board.wait_idle()
    assert not room.runner.jobs
    a, b = Click(OWNER), Click(OWNER)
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
    assert [line.text for line in room.deps.memory.current.lines] == (
        (['Task 1 accepted: "Count the files"'] if first == "Run" else [])
        + room.results
    )
    assert initial.is_finished() and msg.view is None
    assert ("Rejected" if first == "Reject" else "Done") in msg.content


async def test_longest_request_fits_with_the_owner_and_history_notice(room, approval):
    text = "🎯" * 950
    assert "approval" in room.submit(text)
    msg = await room.card()
    assert text in msg.content
    await Click(OWNER).press(msg, "Reject")


async def test_acceptance_is_scrubbed_and_cannot_follow_a_clear(room, approval):
    assert "approval" in room.submit("Notes token=private")
    msg = await room.card()
    await Click(OWNER).press(msg, "Run")
    (line,) = room.deps.memory.current.lines
    assert line.text == 'Task 1 accepted: "Notes [redacted]"'
    assert "approval" in room.submit("Also write this", "b")
    msg = await room.card(1)
    room.deps.memory.forget()
    await Click(OWNER).press(msg, "Run")
    assert not room.deps.memory.current.lines


async def test_only_owner_can_decide(room, approval):
    room.submit()
    msg = await room.card()
    for action in ("Run", "Reject"):
        c = Click(FRIEND)
        await c.press(msg, action)
        assert "Only the bot owner" in c.answer
    assert not room.runner.jobs and room.board.running_count == 0
    await Click(OWNER).press(msg, "Run")
    (await room.runner.started()).finish()


async def test_expired_approval_cannot_run(room, approval, monkeypatch):
    monkeypatch.setattr(task_board, "APPROVAL_SECONDS", 0.2)
    room.submit()
    msg = await room.card()
    run = next(b for b in msg.view.children if b.label == "Run")
    await room.board.wait_settled()
    assert "expired" in msg.content and msg.view is None
    await run.callback(Click(OWNER))
    assert not room.runner.jobs
    assert "approval" in room.submit(call_id="b")


@pytest.mark.parametrize("via", ["button", "id"])
async def test_cancel_during_start_obeys_access_and_waits_for_reaping(room, via):
    room.runner.configure = lambda job: job.start.clear()
    room.submit()
    msg = await room.card()
    job = room.runner.jobs[0]
    await job.spawned.wait()
    job.close_allowed.clear()
    assert not room.board.cancel(1, OTHER)
    await Click(OTHER).press(msg, "Cancel")
    assert not job.abort
    if via == "id":
        assert room.board.cancel(1, FRIEND)
    else:
        await Click(FRIEND).press(msg, "Cancel")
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
    assert "limit reached (1). Cancel one or wait." in room.submit("other", "b")
    msg = await room.card()
    if mode == "owner":
        await Click(OWNER).press(msg, "Run")
    job = await room.runner.started()
    assert "Cancel one or wait" in room.submit("third", "c")
    assert len(room.runner.jobs) == len(room.cards) == 1
    job.finish()


async def test_a_result_keeps_its_formatting_and_cannot_ping(room):
    room.submit()
    job = await room.runner.started()
    report = "**5050**\n\n```py\nif a < b: print(`@everyone`)\n```\n"
    job.result = TaskResult(job.job_id, report + "\u202ehidden <@123>")
    job.finish()
    await room.board.wait_settled()
    (card,) = room.cards
    assert card.content.endswith(report + " hidden <@123>")
    allowed = card.edit.await_args.kwargs["allowed_mentions"]
    assert allowed.to_dict() == discord.AllowedMentions.none().to_dict()


@pytest.mark.parametrize("size", [10, 5000])
async def test_a_result_needs_no_permission_to_attach_files(room, size):
    """Without it Discord refuses every edit that names attachments, even none."""
    room.submit()
    job = await room.runner.started()
    msg = await room.card()
    edit = msg.edit.side_effect

    async def strict(**kwargs):
        if "attachments" in kwargs:
            response = SimpleNamespace(status=403, reason="Forbidden")
            raise discord.Forbidden(response, "Missing Permissions")
        return await edit(**kwargs)

    msg.edit.side_effect = strict
    job.result = TaskResult(job.job_id, "Answer\n```\n" + "x" * size + "\n```")
    job.finish()
    await room.board.wait_settled()
    assert "Answer" in msg.content and msg.view is None
    assert ("(cut)" in msg.content) is (size > 10)
    assert msg.content.count("```") % 2 == 0  # The cut leaves no block open.
    assert len(msg.content.encode("utf-16-le")) <= 4000
    room.deps.notices.send_notice.assert_not_called()


async def test_asking_again_gives_the_result_until_the_conversation_is_cleared(room):
    room.submit("Add 1 to 100")
    job = await room.runner.started()
    job.result = TaskResult(job.job_id, "The sum is 5050.\n\nDetails")
    job.finish()
    await room.board.wait_settled()
    again = room.submit("Add 1 to 100 ", "b")
    unasked = room.submit("Check the sum", "c", fresh=False)
    assert "just ended" in again and "speech" in unasked
    for reply in (again, unasked):
        assert reply.endswith('Result of task 1 ("Add 1 to 100"): The sum is 5050.')
    room.deps.memory.forget()
    assert "5050" not in room.submit("Add 1 to 100", "d")
    assert "5050" not in room.submit("Check the sum", "e", fresh=False)
    assert len(room.runner.jobs) == 1


@pytest.mark.parametrize("pair", [("ord('A')", "ord('a')"), ("f('a  b')", "f('a b')")])
@pytest.mark.parametrize("running", [True, False])
async def test_a_similar_request_is_another_task(room, pair, running):
    room.submit(pair[0])
    job = await room.runner.started()
    if not running:
        job.finish()
        await room.board.wait_settled()
    assert room.submit(pair[1], "b") == "Task 2: Accepted."


@pytest.mark.parametrize(
    "result, line",
    [
        ("## Result\n\n144", "Result: 144"),
        ("**Result**\n\n144\n\nMore", "**Result**: 144"),
        ("Here is the answer:\n\n- 144\n\nMore", "Here is the answer: - 144"),
        ("结果如下：\n\n```python\n5050\n```\n\n说明", "结果如下： 5050"),
        ("5050.\n## Details\nMore", "5050."),
        ("**5050**", "**5050**"),
    ],
)
async def test_the_line_has_the_answer_not_only_what_introduces_it(room, result, line):
    room.submit("Add")
    job = await room.runner.started()
    job.result = TaskResult(job.job_id, result)
    job.finish()
    await room.board.wait_settled()
    assert room.results == [f'Result of task 1 ("Add"): {line}']


async def test_the_whole_line_reaches_the_voice_model(room):
    """OpenAI's limit must not cut it a second time. The answer has the first claim."""
    room.submit("请" * 200)
    job = await room.runner.started()
    job.result = TaskResult(job.job_id, "好" * 340 + "完")
    job.finish()
    await room.board.wait_settled()
    (line,) = room.results
    assert line.endswith("好完") and line.startswith('Result of task 1 ("请请')
    assert len(line.encode()) <= RESULT_LINE_BYTES


async def test_history_never_says_that_a_task_without_a_card_started(room, caplog):
    caplog.set_level("INFO")
    response = SimpleNamespace(status=403, reason="Forbidden")
    error = {"code": 50013, "message": "private"}
    room.channel.send.side_effect = discord.Forbidden(response, error)
    talk = room.deps.memory.current
    talk.record("user", "Please count the files")
    room.submit()
    await room.board.wait_settled()
    assert not room.runner.jobs
    assert [line.text for line in talk.lines] == [
        "Please count the files",
        'Task 1 accepted: "Count the files"',
        *room.results,
    ]
    assert room.results == ['Result of task 1 ("Count the files"): Task did not start.']
    assert "Forbidden 403/50013" in caplog.text and "private" not in caplog.text


async def test_a_refusal_is_logged_by_its_reason_only(room, caplog):
    caplog.set_level("INFO")
    room.submit("private ```code```")
    room.submit("private", "b", fresh=False)
    assert "refused: code_fence." in caplog.text
    assert "refused: no_new_speech." in caplog.text
    assert "private" not in caplog.text


async def test_result_survives_a_failed_card_edit(room):
    room.submit()
    msg = await room.card()
    msg.edit.side_effect = OSError("private")
    job = await room.runner.started()
    job.finish()
    await room.board.wait_settled()
    assert msg.edit.await_count == 3
    assert room.results == ['Result of task 1 ("Count the files"): Done']
    await wait_until(lambda: room.deps.notices.send_notice.called)
    assert "Task 1" in room.deps.notices.send_notice.call_args.args[0]


async def test_approval_edit_failure_cannot_stop_pi(room, approval):
    room.submit()
    msg = await room.card()
    edit = msg.edit.side_effect

    async def failed_approval(**kwargs):
        msg.edit.side_effect = edit
        raise TimeoutError

    msg.edit.side_effect = failed_approval
    await Click(OWNER).press(msg, "Run")
    job = await room.runner.started()
    job.finish()
    await room.board.wait_settled()
    assert "Done" in msg.content and msg.view is None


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
    await Click(OWNER).press(room.cards[0], "Run")
    running = await room.runner.started()
    room.runner.configure = lambda job: job.start.clear()
    await Click(OWNER).press(room.cards[1], "Run")
    await wait_until(lambda: len(room.runner.jobs) == 2)
    starting = room.runner.jobs[1]
    await starting.spawned.wait()
    run = next(b for b in pending.view.children if b.label == "Run")
    room.board.close_sync()
    assert running.abort and starting.abort
    await run.callback(Click(OWNER))
    assert "unavailable" in room.submit("other", "d")
    await room.board.aclose()
    assert len(room.runner.jobs) == 2 and starting.closed and running.closed
    assert all(msg.view is None for msg in room.cards)
    assert len(room.results) == 3 and room.runner.closed
    assert all("Stopped: the session ended." in msg.content for msg in room.cards)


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
    assert "waiting for approval" in room.submit("  Count the files\n", "b")
    assert "speech" in room.submit("Other", "c", fresh=False)
    assert "approval" in room.submit("Other", "d")
    msg = await room.card()
    await Click(OWNER).press(msg, "Run")
    first = await room.runner.started()
    now += 70
    assert "still running" in room.submit("Count the files", "e")
    first.finish()
    await room.board.wait_idle()
    now += 59
    assert "just ended" in room.submit("Count the files", "f")
    now += 2
    assert "Already" in room.submit("Different", "a")
    assert "speech" in room.submit("Count the files", "g", fresh=False)
    assert "approval" in room.submit("Count the files", "h")


@pytest.mark.parametrize("case", ["timeout", "cancel", "error"])
async def test_uncertain_work_takes_fresh_speech_after_a_minute(
    room, monkeypatch, case
):
    now = 20.0
    monkeypatch.setattr(task_board, "monotonic", lambda: now)
    if case == "error":

        def fail(job):
            job.run = AsyncMock(side_effect=OSError("private"))

        room.runner.configure = fail
    room.submit()
    if case != "error":
        job = await room.runner.started()
        job.result = TaskResult(job.job_id, "May have run", OUTCOME_UNKNOWN)
        if case == "cancel":
            assert room.board.cancel(1, FRIEND)
        else:
            job.finish()
    await room.board.wait_settled()
    expected = {
        "timeout": "May have run",
        "cancel": "Check what ran",
        "error": "may have run",
    }
    assert expected[case] in room.cards[0].content
    assert "just ended" in room.submit(call_id="b")
    now += 61
    assert "speech" in room.submit(call_id="c", fresh=False)
    assert len(room.runner.jobs) == 1
    assert "Accepted" in room.submit(call_id="d")


@pytest.mark.parametrize("action", ["Cancel", "Reject"])
async def test_unapproved_text_can_be_requested_again(room, approval, action):
    room.submit()
    msg = await room.card()
    who = FRIEND if action == "Cancel" else OWNER
    await Click(who).press(msg, action)
    await room.board.wait_settled()
    assert "approval" in room.submit(call_id="b")


async def test_pi_never_received_the_prompt(room):
    room.submit()
    job = await room.runner.started()
    job.result = TaskResult(job.job_id, "Please retry", NOT_STARTED)
    job.finish()
    await room.board.wait_settled()
    assert "Accepted" in room.submit(call_id="b")


async def test_one_speech_snapshot_for_all_calls_answering_an_utterance(room):
    fresh = True
    accepted, reason = room.board.submit("bad", "a" * 2000, fresh_speech=fresh)
    assert not accepted and "1,900" in reason
    snapshot = fresh and not accepted
    for i in range(1, 4):
        accepted, reply = room.board.submit(
            str(i), f"Task about {i}", fresh_speech=snapshot
        )
        assert accepted and f"Task {i}" in reply
        fresh &= not accepted
        await asyncio.sleep(0)  # Calls need not arrive together.
    accepted, reply = room.board.submit("later", "Follow up", fresh_speech=fresh)
    assert not accepted and "speech" in reply
    assert len(room.runner.jobs) == 3


async def test_jobs_and_cancel_use_the_number_on_the_card(room, approval):
    room.submit("Compare apples\nwith pears")
    room.submit("Count oranges", "b")
    second = await room.card(1)
    assert room.board.jobs() == (
        (1, "Compare apples", "waiting for approval"),
        (2, "Count oranges", "waiting for approval"),
    )
    await Click(OWNER).press(second, "Run")
    job = await room.runner.started()
    assert room.board.jobs()[1] == (2, "Count oranges", "working")
    assert room.board.cancel(2, FRIEND)
    await room.board.wait_idle()
    assert job.closed and not room.board.cancel(2, FRIEND)
    assert room.board.jobs() == ((1, "Compare apples", "waiting for approval"),)


@pytest.mark.parametrize("fail", [False, True])
async def test_long_result_attaches_scrubbed_text_or_marks_the_cut(room, fail):
    room.submit("Summarize " + "q" * 300 + "\nSecond line")
    job = await room.runner.started()
    msg = await room.card()
    edit = msg.edit.side_effect
    files = []

    async def upload(**kwargs):
        if attachments := kwargs.get("attachments"):
            (file,) = attachments
            assert file.filename == "task-1.txt"
            files.append(file.fp.read().decode())
            if fail:
                raise OSError
        await edit(**kwargs)

    msg.edit.side_effect = upload
    result = "Report: token=private\n" + "😀" * 3000 + " end"
    job.result = TaskResult(job.job_id, result)
    job.finish()
    await room.board.wait_settled()
    assert files == [result.replace("token=private", "[redacted]")]
    assert len(msg.content.encode("utf-16-le")) <= 4000
    assert "Summarize" in msg.content and "q" * 200 not in msg.content
    assert "Report:" in msg.content and "private" not in msg.content
    assert ("cut" if fail else "attached") in msg.content


async def test_prompt_normalizes_only_layout(room):
    text = (
        "/Users/me/project\r\n\tImplement bearer token authentication in api.py.\r"
        "Install sk-learn. Invalid password: try again. Set token = next(it). 👨‍👩‍👧‍👧 می‌روم"
    )
    expected = text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ")
    room.submit(text)
    job = await room.runner.started()
    assert job.request.text == expected and expected in room.cards[0].content
    job.finish()


async def test_board_passes_one_short_scrubbed_line_for_each_request(room):
    room.submit("Check password=short\nnot in the label")
    first = await room.runner.started()
    first.result = TaskResult(
        first.job_id, "  Ready.\r\nTwo changes. token=secret\r\n \r\nCard only."
    )
    first.finish()
    await room.board.wait_settled()
    room.submit("x" * 300, "b")
    second = await room.runner.started()
    second.result = TaskResult(second.job_id, "好" * 12000)
    second.finish()
    await room.board.wait_settled()
    assert room.results == [
        'Result of task 1 ("Check [redacted]"): Ready. Two changes. [redacted]',
        'Result of task 2 ("' + "x" * 29 + '…"): ' + "好" * 380 + "…",
    ]


async def test_result_reaches_card_after_callback_and_cleanup_errors(
    room, caplog, monkeypatch
):
    def notify(line):
        raise RuntimeError("private callback")

    monkeypatch.setattr(room.deps.news, "offer", notify)
    room.board.submit("a", "Compare", fresh_speech=True)
    job = await room.runner.started()
    close = job.aclose

    async def fail():
        await close()
        raise OSError("private cleanup")

    job.aclose = fail
    job.finish()
    await room.board.wait_settled()
    assert "Done" in room.cards[0].content and not room.board.jobs()
    assert "private" not in caplog.text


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
            await Click(FRIEND).press(msg, "Cancel")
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
