"""Every model, opened both ways, from Discord's voice packets to the loudspeaker."""

import asyncio

import pytest

from src.bot.session import link_recovery
from tests.support.live_sessions import Card
from tests.support.stack import MODELS, QUIET, USER, VOICE, OpenAILive, stack
from tests.support.sessions import wait_until

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.parametrize("trigger", ["press", "wake"]),
    pytest.mark.parametrize("model", MODELS, ids=lambda m: m.name),
]


async def test_an_answer_is_heard_and_the_call_ends_by_itself(
    model, trigger, monkeypatch
):
    async with stack(model, trigger, monkeypatch, LIVE_WINDOW_IDLE_SECONDS=0.2) as bot:
        await bot.open()
        await bot.ask()
        await bot.model.finish()
        await wait_until(lambda: bot.standby)
        reason = "answered" if bot.manual else "idle"
        assert bot.runtime.status.last_close_reason == reason
        await wait_until(lambda: bot.model.ended == 1)
        assert not bot.notices


async def test_hanging_up_ends_the_call_and_keeps_the_history(
    model, trigger, monkeypatch
):
    async with stack(model, trigger, monkeypatch) as bot:
        await bot.open()
        bot.pace = 0.02
        await bot.ask(seconds=4)
        await bot.session.live.hangup_live_window(bot.ctx)
        assert bot.standby and await bot.silent()
        assert "ended" in bot.ctx.send.await_args.args[0]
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


async def test_withdrawal_ends_everything_at_once(model, trigger, monkeypatch):
    async with stack(model, trigger, monkeypatch) as bot:
        await bot.open()
        bot.pace = 0.02
        await bot.ask("a secret", "a long answer", seconds=4)
        await bot.withdraw()
        played, heard = bot.played, bot.model.heard
        await bot.frames(*VOICE)
        await wait_until(lambda: bot.standby)
        assert bot.played <= played + 1  # One frame to fade out.
        assert bot.model.heard == heard
        await bot.release()
        await bot.opt_in()
        await bot.open()
        assert not bot.model.told


async def test_withdrawal_after_a_call_forgets_it(model, trigger, monkeypatch):
    async with stack(model, trigger, monkeypatch) as bot:
        await bot.open()
        await bot.ask("a secret", "a long answer", seconds=4)
        await bot.session.live.hangup_live_window(bot.ctx)
        await bot.release()
        await bot.withdraw()
        await bot.opt_in()
        await bot.open()
        assert not bot.model.told


async def test_clearing_starts_the_next_call_afresh(model, trigger, monkeypatch):
    async with stack(model, trigger, monkeypatch) as bot:
        await bot.open()
        await bot.ask()
        await bot.session.live.clear_history(bot.ctx)
        assert "End the call first" in bot.ctx.send.await_args.args[0]
        await bot.session.live.hangup_live_window(bot.ctx)
        await bot.session.live.clear_history(bot.ctx)
        assert "Done." in bot.ctx.send.await_args.args[0]
        await bot.session.live.clear_history(bot.ctx)
        assert "no earlier conversation" in bot.ctx.send.await_args.args[0]
        await bot.release()
        await bot.open()  # Without a new 👂: the consent is untouched.
        assert not bot.model.told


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
        await bot.session.handle_pushtotalk_reaction(USER, True, bot.member)
        await bot.frames(*VOICE)
        await asyncio.sleep(0.05)
        assert (bot.model.heard, bot.model.calls) == (heard, calls)
        assert bot.standby
        await bot.release()
        Card(bot.session, ear={USER} if trigger == "wake" else ())
        assert await bot.session.reconcile_after_gateway_reset()
        await bot.open()
        await bot.ask("another question")


async def test_a_call_cannot_be_switched_away(model, trigger, monkeypatch):
    async with stack(model, trigger, monkeypatch) as bot:
        await bot.open()
        await bot.session.set_provider(bot.ctx, model.name)
        assert "Finish the current call" in bot.ctx.send.await_args.args[0]
        await bot.ask()


async def test_a_broken_connection_is_reported_and_the_next_call_works(
    model, trigger, monkeypatch
):
    async with stack(model, trigger, monkeypatch) as bot:
        await bot.open()
        await bot.speak()
        await bot.model.drop()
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
