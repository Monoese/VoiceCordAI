"""Runtime MARKER checks: unexpected exception text never reaches the logs.

Each test raises an exception whose text is a secret-shaped MARKER through a
converted `log_unexpected()` path and asserts the log carries only the type name.
"""

from __future__ import annotations

import asyncio
import gc
import logging
import re
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import discord
import pytest
from discord.ext import commands

import main
from src.ai_services.interface import LiveProvider
from src.bot.session.ai_service_coordinator import AIServiceCoordinator
from src.bot.session.session_ui_manager import SessionUIManager
from src.bot.state import BotState
from src.config.config import Config
from src.exceptions import ConfigurationError
from src.utils.logger import configure_logging
from src.utils.safe_log import log_unexpected
from tests.support.live_harness import ALICE, make_harness
from tests.support.call_only_provider import FunctionCall
from tests.support.fake_runner import TaskHarness
from src.core.tasks import TaskResult

MARKER = "sk-" + uuid4().hex


@pytest.fixture(autouse=True)
def _no_provider_content(monkeypatch):
    monkeypatch.setattr(Config, "LOG_PROVIDER_CONTENT", False)


def _assert_type_only(
    caplog: pytest.LogCaptureFixture, type_name: str = "RuntimeError"
) -> None:
    assert MARKER not in caplog.text
    assert type_name in caplog.text
    assert all(record.exc_info is None for record in caplog.records)


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["send", "edit", "delete", "result"])
async def test_task_privacy_matrix(fault, caplog):
    h = TaskHarness()
    try:
        if fault == "send":
            h.channel.send.side_effect = RuntimeError(MARKER)
        window = await h.open()
        window.request(FunctionCall("task", "run_task", {"text": MARKER}))
        if fault != "send":
            job = await h.runner.started()
            card = h.cards[0]
            if fault == "delete":
                card.delete.side_effect = RuntimeError(MARKER)
                h.gateway.cancel_task(42)
            else:
                if fault == "edit":
                    card.edit.side_effect = RuntimeError(MARKER)
                job.result = TaskResult(job.job_id, "completed", MARKER, MARKER)
                job.finish()
        await h.gateway.wait_settled()
        if fault != "result":
            _assert_type_only(caplog)
        assert MARKER not in caplog.text + repr(window.responses) + repr(
            h.channel.send.await_args_list
        )
        assert all(MARKER not in repr(c.edit.await_args_list) for c in h.cards)
    finally:
        await h.close()


def test_log_unexpected_logs_type_and_ref_without_text_or_traceback(caplog):
    logger = logging.getLogger("vcai.test.safe_log")
    with caplog.at_level(logging.DEBUG, logger=logger.name):
        ref = log_unexpected(logger, "Thing %s failed", 7, exc=RuntimeError(MARKER))
    assert re.fullmatch(r"[0-9a-f]{8}", ref)
    [record] = caplog.records
    assert record.levelno == logging.WARNING
    assert record.getMessage() == f"Thing 7 failed (RuntimeError, ref={ref})"
    assert record.exc_info is None
    assert record.filename == "test_privacy_logging.py"  # stacklevel=2 keeps the caller
    _assert_type_only(caplog)


def test_log_unexpected_attaches_traceback_only_when_opted_in(caplog, monkeypatch):
    monkeypatch.setattr(Config, "LOG_PROVIDER_CONTENT", True)
    logger = logging.getLogger("vcai.test.safe_log")
    exc = RuntimeError(MARKER)
    with caplog.at_level(logging.DEBUG, logger=logger.name):
        log_unexpected(logger, "Thing failed", exc=exc, level=logging.ERROR)
    [record] = caplog.records
    assert record.levelno == logging.ERROR
    assert record.exc_info is not None and record.exc_info[1] is exc


@pytest.mark.asyncio
async def test_live_task_failure_logs_type_only(caplog):
    async def failing_health(_notice):
        raise RuntimeError(MARKER)

    h = await make_harness(health_hook=failing_health)
    grant = h.consent.grant(ALICE)
    with caplog.at_level(logging.DEBUG, logger="src.bot.session.live_window"):
        assert h.rt.on_wake_word_detected(ALICE, grant.token) == "opened"
        await h.settle()
        h.provider.fail_all(OSError("socket refused"))
        await h.settle()
    assert h.health, "open failure should have emitted a health notice"
    assert "Live task live-health" in caplog.text
    _assert_type_only(caplog)
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_live_close_failure_logs_and_reports_type_only(caplog, monkeypatch):
    h = await make_harness()
    session = await h.open_active()

    async def failing_close(reason, *, quarantine=False):
        raise RuntimeError(MARKER)

    monkeypatch.setattr(session, "close", failing_close)
    with caplog.at_level(logging.DEBUG, logger="src.bot.session.live_window"):
        assert h.rt.hangup() is True
        await h.settle()
    assert h.rt.last_result is not None
    assert h.rt.last_result.error == "RuntimeError"
    assert "close failed" in caplog.text
    _assert_type_only(caplog)
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_live_status_callback_failure_logs_type_only(caplog):
    async def failing_status(_status):
        raise RuntimeError(MARKER)

    h = await make_harness(status_hook=failing_status)
    grant = h.consent.grant(ALICE)
    with caplog.at_level(logging.DEBUG, logger="src.bot.session.live_window"):
        assert h.rt.on_wake_word_detected(ALICE, grant.token) == "opened"
        await h.settle()
    assert h.statuses, "opening should have published a status"
    assert "Live status callback failed" in caplog.text
    _assert_type_only(caplog)
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_dispose_manager_failure_logs_type_only(caplog):
    manager = MagicMock(spec=LiveProvider)
    manager.aclose = AsyncMock(side_effect=RuntimeError(MARKER))
    coord = AIServiceCoordinator(BotState(), {}, guild_id=1)
    with caplog.at_level(
        logging.DEBUG, logger="src.bot.session.ai_service_coordinator"
    ):
        await coord.dispose_manager(manager, "openai")
    manager.aclose.assert_awaited_once()
    assert "Error closing 'openai' client" in caplog.text
    _assert_type_only(caplog)


@pytest.mark.asyncio
async def test_send_notice_discord_error_logs_type_only(caplog):
    response = MagicMock(status=500, reason="Internal Server Error")
    ui = SessionUIManager(MagicMock(id=1), BotState())
    message = MagicMock()
    message.channel.send = AsyncMock(
        side_effect=discord.HTTPException(response, MARKER)
    )
    ui.standby_message = message
    with caplog.at_level(logging.DEBUG, logger="src.bot.session.session_ui_manager"):
        await ui.send_notice("hello")
    message.channel.send.assert_awaited_once_with("hello")
    assert "Failed to send notice in guild 1" in caplog.text
    _assert_type_only(caplog, "HTTPException")


@pytest.mark.asyncio
async def test_state_listener_failure_logs_type_only(caplog):
    state = BotState()

    async def failing_listener():
        raise RuntimeError(MARKER)

    state.subscribe_to_state_changes(failing_listener)
    with caplog.at_level(logging.DEBUG, logger="src.bot.state"):
        await state.set_active_ai_provider_name("gemini")
        for _ in range(3):
            await asyncio.sleep(0)
    assert "State listener failed" in caplog.text
    _assert_type_only(caplog)


def _raise_marker():
    raise RuntimeError(MARKER)


def test_log_unexpected_names_the_place_but_not_the_text(caplog):
    try:
        _raise_marker()
    except RuntimeError as exc:
        log_unexpected(logging.getLogger("vcai.test"), "Thing failed", exc=exc)
    assert re.search(
        r"RuntimeError at test_privacy_logging\.py:\d+ _raise", caplog.text
    )
    _assert_type_only(caplog)


@pytest.mark.parametrize("opted_in", [False, True])
def test_library_tracebacks_are_reduced_in_both_outputs(
    opted_in, monkeypatch, tmp_path, capsys
):
    """discord.py logs exceptions raised by our event handlers with their text."""
    monkeypatch.setattr(Config, "LOG_PROVIDER_CONTENT", opted_in)
    monkeypatch.setattr(Config, "BASE_DIR", tmp_path)
    monkeypatch.setattr(Config, "LOG_FILE", "bot.log")
    root = logging.getLogger()
    before, level = list(root.handlers), root.level
    try:
        configure_logging()
        try:
            _raise_marker()
        except RuntimeError:
            logging.getLogger("discord.client").exception("Ignoring exception")
        for text in (capsys.readouterr().err, (tmp_path / "bot.log").read_text()):
            assert "RuntimeError" in text and "_raise_marker" in text
            assert (MARKER in text) is opted_in
    finally:
        for handler in set(root.handlers) - set(before):
            root.removeHandler(handler)
            handler.close()
        root.setLevel(level)


@pytest.mark.asyncio
async def test_loop_and_command_errors_log_type_only(caplog):
    asyncio.get_running_loop().set_exception_handler(main.log_loop_error)

    async def fail():
        _raise_marker()

    task = asyncio.create_task(fail())
    await asyncio.wait({task})
    del task
    gc.collect()
    assert "never retrieved" in caplog.text
    ctx = MagicMock(command="connect", cog=None)
    ctx.command = MagicMock(__str__=lambda _: "connect")
    ctx.command.has_error_handler.return_value = False
    error = commands.CommandInvokeError(RuntimeError(MARKER))
    await main.on_command_error(ctx, error)
    assert "Unhandled command error in connect (RuntimeError" in caplog.text
    _assert_type_only(caplog)


@pytest.mark.asyncio
async def test_debug_mode_does_not_log_callback_arguments(caplog):
    loop = asyncio.get_running_loop()
    loop.set_exception_handler(main.log_loop_error)
    loop.set_debug(True)
    try:
        loop.call_soon(lambda _: _raise_marker(), "private")  # Short: not elided.
        await asyncio.sleep(0)
    finally:
        loop.set_debug(False)
    assert "Exception in callback" in caplog.text and "private" not in caplog.text
    _assert_type_only(caplog)


@pytest.mark.asyncio
@pytest.mark.parametrize("opted_in", [False, True])
async def test_slow_callback_warnings_hide_their_arguments(
    monkeypatch, capsys, opted_in
):
    monkeypatch.setattr(Config, "LOG_PROVIDER_CONTENT", opted_in)
    monkeypatch.setattr(Config, "LOG_FILE", "")
    root, loop = logging.getLogger(), asyncio.get_running_loop()
    before, level = list(root.handlers), root.level
    monkeypatch.setattr(loop, "slow_callback_duration", 0.0)
    try:
        configure_logging()
        loop.set_debug(True)
        loop.call_soon(_ignore, "(private)")  # Short: not elided.
        await asyncio.sleep(0)
        await asyncio.sleep(0)
    finally:
        loop.set_debug(False)
        for handler in set(root.handlers) - set(before):
            root.removeHandler(handler)
            handler.close()
        root.setLevel(level)
    text = capsys.readouterr().err
    assert "_ignore" in text and "seconds" in text
    assert ("private" in text) is opted_in


def _ignore(_value):
    pass


def test_a_fatal_error_exits_without_printing_its_text(monkeypatch, caplog, capsys):
    async def fail():
        _raise_marker()

    monkeypatch.setattr(main, "main", fail)
    with pytest.raises(SystemExit) as stopped:
        main.run()
    assert stopped.value.code == 1
    assert "The bot stopped (RuntimeError at " in caplog.text
    assert MARKER not in "".join(capsys.readouterr())
    _assert_type_only(caplog)


@pytest.mark.parametrize(
    "error, hint",
    [
        (ConfigurationError("LIVE_VOICE is wrong."), "LIVE_VOICE is wrong."),
        (discord.LoginFailure(MARKER), "Discord rejected DISCORD_TOKEN"),
        (discord.PrivilegedIntentsRequired(None), "Message Content Intent"),
    ],
)
def test_a_problem_only_a_person_can_fix_has_its_own_exit_status(
    monkeypatch, caplog, error, hint
):
    monkeypatch.setattr(main, "main", AsyncMock(side_effect=error))
    with pytest.raises(SystemExit) as stopped:
        main.run()
    assert stopped.value.code == 78
    assert hint in caplog.text and MARKER not in caplog.text


def test_asyncio_errors_are_logged_by_type(monkeypatch, capsys):
    monkeypatch.setattr(Config, "LOG_PROVIDER_CONTENT", False)
    monkeypatch.setattr(Config, "LOG_FILE", "")
    root = logging.getLogger()
    before, level = list(root.handlers), root.level
    try:
        configure_logging()
        # As in asyncio.unix_events, which logs the exception as an argument.
        logging.getLogger("asyncio").warning("failed: %s", RuntimeError(MARKER))
    finally:
        for handler in set(root.handlers) - set(before):
            root.removeHandler(handler)
            handler.close()
        root.setLevel(level)
    text = capsys.readouterr().err
    assert "failed: RuntimeError" in text and MARKER not in text
