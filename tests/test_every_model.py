"""Every model, opened both ways, from Discord's voice packets to the loudspeaker."""

import asyncio
import threading
import time
from unittest.mock import AsyncMock

import discord
import pytest

from src.ai_services.local_tools import SHOW_TEXT, LEAVE_CALL
from src.bot.session import link_recovery, show_text
from tests.support.live_sessions import Card
from tests.support.sessions import wait_until
from tests.support.stack import (
    MODELS,
    QUIET,
    USER,
    VOICE,
    GeminiLive,
    HearsTheVoice,
    stack,
)

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.parametrize("trigger", ["join", "wake"]),
    pytest.mark.parametrize("model", MODELS, ids=lambda m: m.name),
]


async def test_speak_after_showing_the_details(model, trigger, monkeypatch):
    async with stack(
        model,
        trigger,
        monkeypatch,
        ALLOWED_USER_IDS=frozenset(),
        ALLOWED_ROLE_IDS=frozenset(),
        DELEGATION_MODE="cloud",
        LIVE_ENABLE_WEB_SEARCH=False,
    ) as bot:
        await bot.open()
        await bot.speak()
        server = bot.model.server
        if model is GeminiLive:
            params = server.creates[0]
            instructions = params["system_instruction"]
        else:
            params = server.frames[0]["session"]
            instructions = params["instructions"]
            params = params["delegation"]["responses"]
            assert "show_text" in params["instructions"]
        assert LEAVE_CALL in params["tools"]
        assert SHOW_TEXT in params["tools"] and "run_task" not in str(params["tools"])
        assert "show_text" in instructions and "After the tool confirms" in instructions
        assert "Otherwise, keep listening." in instructions

        posted = asyncio.Event()

        async def send(*args, **kwargs):
            await posted.wait()

        bot.text.send = AsyncMock(side_effect=send)
        await bot.model.request_text(
            title="Steps", text="1. **Jump**\n2. Run @everyone"
        )
        await wait_until(lambda: bot.text.send.await_count)
        assert not bot.model.outputs and not bot.played
        posted.set()
        await wait_until(lambda: bot.model.outputs)
        assert bot.model.outputs == ["Shown in the text channel."]
        bot.text.send.assert_awaited_once()
        sent = bot.text.send.await_args
        assert sent.args == ("**Voice AI · Steps**\n1. **Jump**\n2. Run @everyone",)
        assert sent.kwargs["suppress_embeds"] and "file" not in sent.kwargs
        assert not sent.kwargs.get("delete_after")
        assert (
            sent.kwargs["allowed_mentions"].to_dict()
            == discord.AllowedMentions.none().to_dict()
        )
        await bot.model.after_text()
        await wait_until(lambda: bot.played)
        await bot.model.finish()
        history = bot.session.conversation_memory.current.lines
        shown = [line for line in history if "Shown in the text channel" in line.text]
        assert len(shown) == 1 and "Steps" in shown[0].text and "Jump" in shown[0].text


async def test_a_failed_or_slow_post_is_not_claimed(
    model, trigger, monkeypatch, caplog
):
    async with stack(model, trigger, monkeypatch) as bot:
        await bot.open()
        await bot.speak()
        monkeypatch.setattr(show_text, "POST_TIMEOUT_S", 0.03)

        async def unavailable(*args, **kwargs):
            if trigger == "join":
                raise ValueError("private error")
            await asyncio.Future()

        bot.text.send = AsyncMock(side_effect=unavailable)
        await bot.model.request_text(title="Private", text="private words")
        await wait_until(lambda: bot.model.outputs)
        assert bot.model.outputs == ["Could not be shown."]
        assert bot.text.send.await_count == 1
        assert not any(
            "Private" in line.text
            for line in bot.session.conversation_memory.current.lines
        )
        assert "private error" not in caplog.text and "private words" not in caplog.text


@pytest.mark.parametrize("end", ["withdraw", "clear"])
async def test_a_pending_post_ends_with_its_call(model, trigger, end, monkeypatch):
    async with stack(model, trigger, monkeypatch) as bot:
        await bot.open()
        await bot.speak()
        cancelled = asyncio.Event()

        async def send(*args, **kwargs):
            try:
                await asyncio.Future()
            finally:
                cancelled.set()

        bot.text.send = AsyncMock(side_effect=send)
        await bot.model.request_text(title="Late", text="private")
        await wait_until(lambda: bot.text.send.await_count)
        if end == "withdraw":
            await bot.withdraw()
        else:
            await bot.session.live.clear_history(bot.ctx)
        await asyncio.wait_for(cancelled.wait(), 1)
        assert not bot.model.outputs
        assert not any(
            "private" in line.text
            for line in bot.session.conversation_memory.current.lines
        )


async def test_voice_leave_uses_the_same_call_without_pi(model, trigger, monkeypatch):
    hit = threading.Event()

    def once(self, samples):
        if hit.is_set():
            return 0
        hit.set()
        return 1

    monkeypatch.setattr(HearsTheVoice, "score", once)
    async with stack(model, trigger, monkeypatch, DELEGATION_MODE="cloud") as bot:
        await bot.open()
        await bot.frames(*(VOICE * 6))
        await wait_until(lambda: bot.model.sounds >= 10)
        assert hit.is_set()
        if model is GeminiLive:
            await bot.model.server.send(
                {
                    "event_type": "function_call",
                    "call_id": "bye",
                    "name": "leave_call",
                    "arguments": {},
                }
            )
        else:
            await bot.model.server.parallel_tools("leave_call", [{}])
        await wait_until(lambda: bot.standby)
        assert not bot.session.consent_registry.snapshot.calls
        assert bot.session.live.wake_pool.has_user(USER) == (trigger == "wake")


async def test_admission_and_last_exit_each_sound_once(model, trigger, monkeypatch):
    async with stack(model, trigger, monkeypatch, LIVE_READY_CUE=True) as bot:
        sounds = []
        monkeypatch.setattr(
            bot.session.voice_connection.audio_playback_manager,
            "overlay_cue",
            lambda name: sounds.append(name) or True,
        )
        await bot.open()
        await wait_until(lambda: sounds)
        await bot.click("Join")
        await bot.click("Leave")
        await wait_until(lambda: bot.standby)
        assert sounds == ["live_start", "live_end"]


async def test_an_answer_is_heard_and_the_call_ends_by_itself(
    model, trigger, monkeypatch
):
    limits = {"LIVE_WINDOW_IDLE_SECONDS": 0.2, "LIVE_BUTTON_IDLE_SECONDS": 0.2}
    async with stack(model, trigger, monkeypatch, **limits) as bot:
        await bot.open()
        await bot.ask()
        await bot.model.finish()
        await wait_until(lambda: bot.standby)
        await wait_until(lambda: bot.model.ended == 1)
        if trigger == "join":
            (notice,) = bot.notices  # Join promises to say so.
            assert "left the call after" in notice
            return
        assert not bot.notices


async def test_hanging_up_ends_the_call_and_keeps_the_history(
    model, trigger, monkeypatch
):
    async with stack(model, trigger, monkeypatch) as bot:
        await bot.open()
        bot.pace = 0.02
        await bot.ask(seconds=4)
        await bot.session.live.hangup_live_window(bot.ctx)
        assert await bot.silent()
        await wait_until(lambda: bot.standby)
        assert ("mic is out") in bot.ctx.send.await_args.args[0]
        await wait_until(lambda: bot.model.ended == 1)
        await bot.open()
        assert "a question" in bot.model.told


async def test_only_the_model_can_cut_an_answer_short(model, trigger, monkeypatch):
    async with stack(model, trigger, monkeypatch) as bot:
        await bot.open()
        bot.pace = 0.02
        await bot.ask("first question", "a long answer", seconds=1.2)
        async with bot.talking():
            async with asyncio.timeout(3):
                while not await bot.silent():
                    pass
        assert bot.played in (60, 61)  # 60 full frames and possibly a fade.
        assert bot.active and not bot.notices
        await bot.ask("second question", seconds=1.2)
        if model is GeminiLive:
            await bot.model.interrupted()
            await asyncio.sleep(0.1)
            assert await bot.silent() and bot.active and bot.played < 80


async def test_stopping_ends_the_listening_at_once_and_keeps_what_was_said(
    model, trigger, monkeypatch
):
    async with stack(model, trigger, monkeypatch) as bot:
        await bot.open()
        bot.pace = 0.02
        await bot.ask("a remark", "a long answer", seconds=4)
        await bot.withdraw()
        played, sent = bot.played, len(bot.model.audio)
        await bot.frames(*VOICE)
        await wait_until(lambda: bot.standby)
        assert bot.played <= played + 1  # One frame to fade out.
        # One message may have been on its way already.
        assert len(bot.model.audio) <= sent + 1
        await bot.opt_in()
        await bot.open()
        assert "a remark" in bot.model.told


async def test_clearing_stops_the_answer_and_the_next_connection_starts_afresh(
    model, trigger, monkeypatch
):
    async with stack(model, trigger, monkeypatch) as bot:
        await bot.open()
        bot.pace = 0.02
        await bot.ask("a secret", "a long answer", seconds=4)
        await bot.session.live.clear_history(bot.ctx)
        said = bot.ctx.send.await_args.args[0]
        assert ("Reconnecting everyone") in said
        assert "stored" not in said
        assert await bot.silent()
        await wait_until(lambda: bot.active and bot.model.calls == 2)
        assert not bot.model.told
        await bot.ask()  # Nobody had to join again.


async def test_a_conversation_from_another_model_is_told_in_order(
    model, trigger, monkeypatch
):
    """Each provider writes the same neutral lines in its own format."""
    said = [
        ("user", 'Say "hi"\\n — 你好'),
        ("assistant", "Hi, 你好!"),
        ("user", "And in French?"),
        ("assistant", "Bonjour."),
    ]
    async with stack(model, trigger, monkeypatch) as bot:
        talk = bot.session.conversation_memory.current
        start = time.monotonic()
        for role, text in said:
            talk.record(role, text, now=start)
        talk.begin()
        result = 'Result of task 3 ("Is it done?"): Ready.'
        talk.task_result_sink()(result)
        said.append(("assistant", result))
        # Bob has since withdrawn and is absent when somebody else calls.
        consent = bot.session.consent_registry
        consent.grant(USER + 1)
        talk.record("user", "Bob spoke", now=start)
        consent.revoke_sync(USER + 1)
        talk.record("assistant", "I heard Bob", now=start)
        said.extend([("user", "Bob spoke"), ("assistant", "I heard Bob")])
        await bot.open()
        told = bot.model.told.replace("\\\\", "\\")
        for role, text in said:
            before, found, told = told.partition(text)
            assert found, text
            other = "assistant" if role == "user" else "user"
            assert role in before.lower() and other not in before.lower()


async def test_a_lost_voice_link_stops_the_call_and_keeps_the_history(
    model, trigger, monkeypatch
):
    async with stack(model, trigger, monkeypatch) as bot:
        await bot.open()
        await bot.ask()
        lost = bot.session.handle_voice_connection_update
        assert not await lost(bot.voice.id, None)
        await wait_until(lambda: bot.standby)
        heard = bot.model.heard
        await bot.frames(*VOICE)
        assert bot.model.heard == heard
        assert not await lost(None, bot.voice.id)
        await bot.open()
        assert "a question" in bot.model.told
        await bot.ask("another question")


async def test_a_lost_gateway_stops_listening_until_the_reactions_are_read(
    model, trigger, monkeypatch
):
    monkeypatch.setattr(link_recovery, "GATEWAY_GRACE_S", 0)
    async with stack(model, trigger, monkeypatch) as bot:
        await bot.open()
        await bot.ask()
        bot.session.links.gateway_lost()
        await wait_until(lambda: bot.standby)
        heard, calls = bot.model.heard, bot.model.calls
        assert "Discord reconnects" in (await bot.click("Join")).answer
        await bot.frames(*VOICE)
        await asyncio.sleep(0.05)
        assert (bot.model.heard, bot.model.calls) == (heard, calls)
        assert bot.standby
        view = bot.session.ui_manager.standby_message.view
        Card(bot.session, ear={USER} if trigger == "wake" else ())
        bot.session.ui_manager.standby_message.view = view
        assert await bot.session.reconcile_after_gateway_reset()
        await bot.open()
        await bot.ask("another question")


async def test_selecting_the_current_model_leaves_a_healthy_call_alone(
    model, trigger, monkeypatch
):
    async with stack(model, trigger, monkeypatch) as bot:
        await bot.open()
        await bot.session.set_provider(bot.ctx, model.name)
        assert "Already using" in bot.ctx.send.await_args.args[0]
        await bot.ask()


async def test_talking_again_after_a_broken_connection(model, trigger, monkeypatch):
    async with stack(model, trigger, monkeypatch) as bot:
        await bot.open()
        bot.pace = 0.02
        await bot.ask("earlier question", "cut off", seconds=4)
        await bot.model.drop()
        await wait_until(lambda: bot.model.calls == 2 and bot.active)
        assert "earlier question" in bot.model.told
        assert await bot.silent()
        await bot.ask()


async def test_silence_asks_nothing(model, trigger, monkeypatch):
    async with stack(model, trigger, monkeypatch) as bot:
        await bot.open()
        await bot.frames(*[QUIET] * 20)
        await wait_until(lambda: bot.model.heard)  # It decides what silence is.
        assert bot.active and not bot.notices
