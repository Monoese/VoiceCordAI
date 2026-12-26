import asyncio
import gc
import threading
import weakref
from src.bot.session import task_cards
from types import SimpleNamespace
from unittest.mock import AsyncMock
import pytest
from src.ai_services.events import DelegationStartedEvent, TranscriptDeltaEvent
from src.bot.session.task_gateway import Transcript, amendment
from src.bot.session.task_cards import safe_card
from src.bot.session.live_policy import LiveWindowPolicy
from src.config.config import Config
from src.core.consent import ConsentRegistry
from tests.support.live_harness import owner
from tests.support.fake_runner import ClientProvider, TaskHarness
from tests.support.call_only_provider import FunctionCall
from tests.support.sessions import wait_until


def _task_log(caplog) -> list[str]:
    return [m for m in caplog.messages if m.startswith("Local task ")]


def test_handoff_ignores_background():
    p = LiveWindowPolicy()
    p.request_open(owner(), 0)
    p.on_open_succeeded(1, 0)
    p.on_event(DelegationStartedEvent(1, 1, "a", None, "client", 100, True), 7)
    assert not p.is_quiet() and not p.can_handoff(7.999) and p.can_handoff(8)
    p.observe_output("busy", False, 9)
    p.observe_output("idle", False, 10)
    assert not p.can_handoff(17.999) and p.can_handoff(18)
    assert not p.tick(126)
    assert p.tick(127)[0].background


def test_timeline_and_escaping():
    t = Transcript()
    for i in range(8):
        t.add(
            TranscriptDeltaEvent(
                1,
                1,
                "user" if i % 2 else "assistant",
                "a" * 350,
                i * 100,
                i * 100 + 50,
                str(i),
            )
        )
    interval = t.reserve(2510)
    assert t.reserve(2510) is None
    event = TranscriptDeltaEvent(1, 1, "user", "另外，查一下", 2300, 2500, "x")
    t.add(event)
    t.add(event)
    text, context = t.select(interval)
    assert text == event.delta and amendment(text) == "follow_up"
    assert len(context) <= 6 and sum(len(c.text) for c in context) == 1500
    t.add(TranscriptDeltaEvent(1, 1, "user", "ambiguous", 2500, 2700))
    assert not t.select(t.reserve(2800))[0]
    # Silence cannot turn a stale utterance into a fresh command.
    old = Transcript()
    old.add(event)
    assert old.select(old.reserve(33000)) == ("", ())
    card = safe_card("<@2> <#33> @everyone sk-SECRET ```" + "😀" * 3000)
    assert len(card.encode("utf-16-le")) <= 3800 and not any(
        x in card for x in ("<@", "<#", "@everyone", "SECRET", "`")
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("when", ["active", "closing", "detached"])
async def test_clearing_the_conversation_leaves_a_task_on_its_card(when):
    h = TaskHarness()
    try:
        window = await h.open()
        window.request(FunctionCall("job", "run_task", {"text": "fold"}))
        job = await h.runner.started()
        if when != "active":
            h.rt.hangup()
        if when == "detached":
            await h.session.wait_quiescent()
        ctx = SimpleNamespace(send=AsyncMock())
        await h.session.live.clear_history(ctx)
        if when != "detached":  # Nothing was said, and the call is over.
            assert "A running task goes on" in ctx.send.await_args.args[0]
        await h.session.wait_quiescent()
        assert not job.abort
        await h.open(43)
        job.finish()
        await h.gateway.wait_settled()
        h.cards[0].edit.assert_awaited()
        h.cards[0].delete.assert_not_awaited()
    finally:
        await h.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cause",
    [
        "revoke",
        "clear",
        "leave",
        "cancel",
        "cleanup",
        "access",
        "disclosure",
        "button",
        "finish",
    ],
)
async def test_detached_ptt(cause, monkeypatch, caplog):
    caplog.set_level("INFO")
    h = TaskHarness()
    try:
        window = await h.open()
        window.request(FunctionCall("job", "run_task", {"text": "secret request"}))
        job = await h.runner.started()
        card = h.cards[0]
        view = card.kwargs["view"]
        assert "secret request" not in card.content
        h.rt.on_ptt_removed(42)
        h.consent.revoke_ptt_permit_sync(42)
        await h.session.wait_quiescent()
        assert not job.abort
        assert not h.session.live.cancel_task(43)
        match cause:
            case "revoke":
                await h.session.handle_consent_reaction(42, False)
            case "clear":
                h.consent.revoke_all_sync()
            case "leave":
                await h.session.handle_member_voice_update(
                    h.member, h.member.voice, SimpleNamespace(channel=None)
                )
            case "cleanup":
                h.session.start_cleanup()
            case "disclosure":
                h.consent.advance_disclosure_epoch("live.v1")
            case "access":
                monkeypatch.setattr(Config, "ALLOWED_USER_IDS", {999})
                job.progress()
            case "button":
                interaction = SimpleNamespace(
                    user=h.member,
                    guild_id=h.session.guild.id,
                    channel_id=h.channel.id,
                    message=card,
                    response=SimpleNamespace(defer=AsyncMock()),
                )
                await view.cancel.callback(interaction)
            case "cancel":
                assert h.session.live.cancel_task(42)
            case "finish":
                await h.open(43)
                job.finish()
        assert bool(job.abort) == (cause != "finish")
        await h.gateway.wait_settled()
        if cause == "finish":
            card.edit.assert_awaited_once()
            assert not h.rt.session.responses
        else:
            card.delete.assert_awaited_once()
            card.edit.assert_not_called()
        outcome = (
            "finished status=completed" if cause == "finish" else "cancelled cause="
        )
        started, ended = _task_log(caplog)
        assert " started " in started and outcome in ended
        assert "secret request" not in caplog.text
        assert view.is_finished() and not window.responses and not window.invalid_calls
        if cause == "cleanup":
            await h.session.cleanup()
    finally:
        await h.close()


@pytest.mark.asyncio
async def test_send_race():
    h = TaskHarness()
    try:
        window = await h.open()
        h.sent.clear()
        window.request(FunctionCall("job", "run_task", {"text": "work"}))
        await asyncio.wait_for(h.sending.wait(), 1)
        assert h.gateway.cancel_task(42)
        h.sent.set()
        await h.gateway.wait_settled()
        assert not h.runner.jobs and not window.responses
        h.cards[0].delete.assert_awaited_once()
    finally:
        await h.close()


@pytest.mark.asyncio
async def test_opening_replay_and_stale_socket():
    h = TaskHarness()
    original = h.provider.open_window

    async def opening(**kwargs):
        session = await original(**kwargs)
        kwargs["events"](DelegationStartedEvent(1, 99, "stale", None, "other", None))
        session.request(FunctionCall("early", "run_task", {"text": "queued"}))
        assert not h.gateway.jobs
        return session

    h.provider.open_window = opening
    try:
        window = await h.open()
        job = await h.runner.started()
        assert job.request.text == "queued"
        assert list(h.rt.policy.pending_delegations) == ["early"]
        job.finish()
        await h.gateway.wait_settled()
        assert not h.rt.policy.pending_delegations
        assert window.responses[0][0].output == "Done"
    finally:
        await h.close()


@pytest.mark.asyncio
async def test_cloud_batch():
    h = TaskHarness(local=False)
    try:
        window = await h.open()
        window.request(
            *(
                FunctionCall(str(i), "post_card", {"title": "card", "body": "hello"})
                for i in range(4)
            )
        )
        await h.gateway.wait_settled()
        assert len(h.cards) == 3
        assert len(window.responses) == 1
        assert [r.id for r in window.responses[0]] == list("0123")
        assert [r.output for r in window.responses[0]] == ["Posted"] * 3 + [
            "Unavailable"
        ]
    finally:
        await h.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("before", [False, True])
async def test_a_withdrawal_stops_the_card_but_not_its_answer(before):
    h = TaskHarness(local=False)
    try:
        h.consent.grant(42)
        window = await h.open()
        h.sent.clear()
        if before:
            h.consent.revoke_sync(42)
        window.request(
            FunctionCall("c", "post_card", {"title": "card", "body": "hello"})
        )
        if not before:
            await h.sending.wait()
            h.consent.revoke_sync(42)
        h.sent.set()
        await h.gateway.wait_settled()
        assert [r.output for batch in window.responses for r in batch] == [
            "Unavailable"
        ]
        assert all(card.delete.await_count for card in h.cards)
        assert len(h.cards) == (not before)
        assert h.rt.session is window  # Their push-to-talk call goes on.
    finally:
        await h.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("initial", [False, True])
async def test_revoke_during_render_blocks_discord_write(initial, monkeypatch):
    h = TaskHarness()
    entered, revoked = threading.Event(), threading.Event()

    def render(text):
        entered.set()
        assert revoked.wait(2)
        return safe_card(text)

    def revoke():
        if entered.wait(3):
            h.consent.revoke_sync(42)
            revoked.set()

    thread = threading.Thread(target=revoke)
    thread.start()
    try:
        h.consent.grant(42)
        window = await h.open()
        window.request(FunctionCall("job", "run_task", {"text": "work"}))
        if not initial:
            job = await h.runner.started()
            job.finish()
        monkeypatch.setattr(task_cards, "safe_card", render)
        await h.gateway.wait_settled()
        assert revoked.is_set()
        if initial:
            h.channel.send.assert_not_called()
            assert not h.runner.jobs
        else:
            h.cards[0].edit.assert_not_called()
            h.cards[0].delete.assert_awaited_once()
        assert not window.responses
    finally:
        await h.close()
        thread.join()


@pytest.mark.asyncio
async def test_slow_progress_writer_recomputes_deadline():
    h = TaskHarness()
    try:
        cards = task_cards.TaskCards(h.session.deps, lambda: True)
        assert await cards.send("started")
        cards.next_edit = 0
        editing, allow = asyncio.Event(), asyncio.Event()

        async def blocked(**kwargs):
            editing.set()
            await allow.wait()

        h.cards[0].edit.side_effect = blocked
        writer = asyncio.create_task(cards.progress("working"))
        await asyncio.wait_for(editing.wait(), 1)
        queued = asyncio.create_task(cards.progress("checking"))
        await asyncio.sleep(0)
        allow.set()
        await asyncio.wait_for(queued, 1)
        await asyncio.sleep(0)
        assert h.cards[0].edit.await_count == 1
        cards.stop()
        await writer
    finally:
        await h.close()


def test_long_word_and_truncated_credentials():
    assert task_cards.scrub("x" * 12000) == "x" * 12000
    assert "private" not in task_cards.scrub('password="private phrase' + "x" * 12000)
    assert "private" not in task_cards.scrub("Authorization: Bearer private")


@pytest.mark.asyncio
@pytest.mark.parametrize("failures", [1, 2])
async def test_final_card_is_retried_once_then_reported(failures, caplog):
    h = TaskHarness()
    try:
        window = await h.open()
        window.request(FunctionCall("task", "run_task", {"text": "hello"}))
        job = await h.runner.started()
        card = h.cards[0]
        card.edit.side_effect = [RuntimeError()] * failures + [None]
        job.finish()
        await h.gateway.wait_settled()
        assert card.edit.await_count == 2
        assert ("result not delivered" in caplog.text) is (failures == 2)
        assert window.responses  # The voice reply does not depend on the card.
    finally:
        await h.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("offset", [100, None, 0, 150])
async def test_a_repeated_delegation_after_the_task_does_not_invite_a_repeat(offset):
    """The model may ask again by itself; the first task may already have acted."""
    h = TaskHarness(provider=ClientProvider(ConsentRegistry("live.v1")))
    try:
        window = await h.open()
        window.delegate("do it")  # Its words end at 100 ms.
        job = await h.runner.started()
        job.finish()
        await h.gateway.wait_settled()
        told = len(window.spoken)
        window.emit(
            DelegationStartedEvent(
                window.window_epoch, 1, "again", None, "client", offset, True
            )
        )
        await h.gateway.wait_settled()
        extra = window.spoken[told:]
        assert not any("repeat" in text or "retry" in text for text in extra)
        assert len(extra) == (0 if offset == 100 else 1)
        window.offset = 200
        window.delegate("something else")  # A new request still works.
        assert (await h.runner.started()) is not job
        assert len(h.runner.jobs) == 2
    finally:
        await h.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("offset", ["same", None])
async def test_a_repeated_delegation_never_asks_to_run_the_task_again(offset):
    h = TaskHarness(provider=ClientProvider(ConsentRegistry("live.v1")))
    try:
        window = await h.open()
        window.delegate("do it")
        job = await h.runner.started()
        at = window.offset if offset == "same" else None
        window.emit(
            DelegationStartedEvent(
                window.window_epoch, 1, "again", None, "client", at, True
            )
        )
        await wait_until(lambda: "again" not in h.rt.policy.pending_delegations)
        await asyncio.sleep(0.01)
        if offset == "same":
            assert not window.spoken  # The running task already has these words.
        else:
            assert len(window.spoken) == 1 and "still running" in window.spoken[0]
        assert job.streaming and not job.amendments
        job.finish()
        await h.gateway.wait_settled()
    finally:
        await h.close()


@pytest.mark.asyncio
async def test_a_call_that_ended_before_its_task_began_is_not_remembered():
    """What was said earlier in the call must go when consent is withdrawn."""
    h = TaskHarness(provider=ClientProvider(ConsentRegistry("live.v1")))
    h.consent.grant(42)
    call = await h.open()
    h.sent.clear()
    call.delegate("do it")
    await h.sending.wait()
    h.rt.on_ptt_removed(42)
    h.consent.revoke_ptt_permit_sync(42)
    await wait_until(lambda: h.rt.session is None)
    h.sent.set()
    (await h.runner.started()).finish()
    await h.gateway.wait_settled()
    await h.session.handle_consent_reaction(42, False)

    ref = weakref.ref(call)
    h.provider.sessions.clear()  # The fakes keep everything they made.
    h.runner.jobs.clear()
    del call
    await wait_until(lambda: gc.collect() >= 0 and ref() is None)
    await h.close()


@pytest.mark.asyncio
async def test_a_wrong_tool_after_the_task_does_not_invite_a_repeat():
    h = TaskHarness()
    try:
        window = await h.open()
        window.request(FunctionCall("job", "run_task", {"text": "work"}))
        (await h.runner.started()).finish()
        await h.gateway.wait_settled()
        window.request(FunctionCall("other", "unknown_tool", {}))
        await h.gateway.wait_settled()
        assert "no new task" in str(window.responses[-1])
    finally:
        await h.close()


@pytest.mark.asyncio
async def test_a_later_delegation_cannot_use_words_from_before_a_cancel():
    h = TaskHarness(provider=ClientProvider(ConsentRegistry("live.v1")))
    try:
        window = await h.open()
        window.delegate("tidy up")
        await h.runner.started()
        epoch = h.rt.window_epoch
        window.emit(TranscriptDeltaEvent(epoch, 1, "user", " the photos", 100, 200))
        assert h.gateway.cancel_task(42)
        await h.gateway.wait_settled()
        for offset in (200, 300):  # Silence follows the old words.
            window.emit(
                DelegationStartedEvent(
                    epoch, 1, str(offset) + "x", None, "client", offset, True
                )
            )
            await h.gateway.wait_settled()
        assert len(h.runner.jobs) == 1
    finally:
        await h.close()
