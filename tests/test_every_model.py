"""Every model, opened both ways, from Discord's voice packets to the loudspeaker."""

import asyncio
import time

import pytest

from src.bot.session import link_recovery
from tests.support.live_sessions import Card
from tests.support.stack import (
    MODELS,
    QUIET,
    USER,
    VOICE,
    GeminiLive,
    OpenAILive,
    stack,
)
from tests.support.sessions import wait_until

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.parametrize("trigger", ["press", "wake"]),
    pytest.mark.parametrize("model", MODELS, ids=lambda m: m.name),
]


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
        if bot.shared and trigger == "press":
            (notice,) = bot.notices  # Join promises to say so.
            assert "took you out of the call" in notice
            return
        assert not bot.notices
        if not bot.shared:
            reason = "answered" if bot.manual else "idle"
            assert bot.runtime.status.last_close_reason == reason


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
        assert ("You left" if bot.shared else "ended") in bot.ctx.send.await_args.args[
            0
        ]
        await wait_until(lambda: bot.model.ended == 1)
        await bot.release()
        await bot.open()
        assert "a question" in bot.model.told


async def test_the_speaker_can_cut_an_answer_short(model, trigger, monkeypatch):
    async with stack(model, trigger, monkeypatch) as bot:
        await bot.open()
        bot.pace = 0.02
        await bot.ask("first question", "a long answer", seconds=4)
        if bot.manual:
            await bot.open()
            assert await bot.silent()
        else:
            async with bot.talking():
                if model is GeminiLive:
                    # It gives way by itself, says nothing, and must not be cut off.
                    await asyncio.sleep(0.5)
                    assert not await bot.silent() and bot.active
                    return
                if model is not OpenAILive:
                    # This model decides itself what an interruption is.
                    await asyncio.sleep(0.5)
                    assert not await bot.silent()
                    await bot.model.interrupted()
                async with asyncio.timeout(3):
                    while not await bot.silent():
                        pass
        assert bot.played < 80  # Of 200 frames.
        assert bot.active and not bot.notices
        await bot.ask("second question")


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
        assert ("stays in the call" if bot.shared else "ended the call") in said
        assert "stored" not in said
        assert await bot.silent()
        if bot.shared:
            await wait_until(lambda: bot.active and bot.model.calls == 2)
            assert not bot.model.told
            await bot.ask()  # Nobody had to join again.
            return
        await wait_until(lambda: bot.standby)
        await bot.session.live.clear_history(bot.ctx)
        assert "no earlier conversation" in bot.ctx.send.await_args.args[0]
        await bot.release()
        await bot.open()  # Without a new 👂: the consent is untouched.
        assert not bot.model.told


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
        await bot.release()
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
        await bot.release()
        if bot.shared:
            assert "reconnecting to Discord" in (await bot.click("Join")).answer
        else:
            await bot.session.handle_pushtotalk_reaction(USER, True, bot.member)
        await bot.frames(*VOICE)
        await asyncio.sleep(0.05)
        assert (bot.model.heard, bot.model.calls) == (heard, calls)
        assert bot.standby
        await bot.release()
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
        assert "already set" in bot.ctx.send.await_args.args[0]
        await bot.ask()


async def test_talking_again_after_a_broken_connection(model, trigger, monkeypatch):
    async with stack(model, trigger, monkeypatch) as bot:
        await bot.open()
        if bot.shared:
            bot.pace = 0.02
            await bot.ask("earlier question", "cut off", seconds=4)
        else:
            await bot.speak()
        await bot.model.drop()
        if bot.shared:
            await wait_until(lambda: bot.model.calls == 2 and bot.active)
            assert "earlier question" in bot.model.told
            assert await bot.silent()
        else:
            await wait_until(lambda: bot.standby)
            assert len(bot.notices) == 1
            await bot.release()
            await bot.open()
        await bot.ask()


async def test_silence_asks_nothing(model, trigger, monkeypatch):
    async with stack(model, trigger, monkeypatch) as bot:
        await bot.open()
        await bot.frames(*[QUIET] * 20)
        if not bot.manual:
            await wait_until(lambda: bot.model.heard)  # It decides what silence is.
            assert bot.active and not bot.notices
            return
        await bot.release()
        await wait_until(lambda: bot.standby)
        (notice,) = bot.notices
        assert "didn't hear anything" in notice
        await wait_until(lambda: bot.model.ended == 1)
