"""The same gateway must work over both client delegation and independent calls."""

import asyncio
import os
import sys
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.config.config import Config
from src.core.tasks import TaskResult
from src.bot.session.live_policy import LiveWindowState
from src.ai_services.harness import PiLaunch, PiSupervisor
from src.ai_services.events import TranscriptDeltaEvent
from src.bot.cogs.voice_cog import VoiceCog
from tests.support.call_only_provider import FunctionCall
from tests.support.task_contract import contract
from tests.support.sessions import wait_until

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.parametrize("transport", ["loopback", "calls"]),
]


@pytest.mark.parametrize(
    "extra,action",
    [("", None), ("Actually Tokyo", "steer"), ("另外查一下", "follow_up")],
)
async def test_result_and_amendment(transport, extra, action):
    async with contract(transport) as peer:
        h = peer.h
        await peer.request("weather", late=True)
        job = await h.runner.started()
        assert job.request.text == "weather"
        hold = next(iter(h.rt.policy.pending_delegations.values()))
        if action:
            h.clock.advance(3)
            await peer.request(extra)
            await wait_until(lambda: job.amendments)
            assert (
                job.amendments[0].action == action and job.amendments[0].text == extra
            )
            assert list(h.rt.policy.pending_delegations.values()) == [hold]
        job.finish()
        assert (await peer.delivered())[-1] == "Done"
        assert not h.rt.policy.pending_delegations
        assert len(h.cards) == len(h.runner.jobs) == 1
        assert h.cards[0].edit.await_args.kwargs["view"] is None
        if peer.server:
            assert peer.server.frames[-1]["delegation_id"] == str(peer.offset)


@pytest.mark.parametrize(
    "end", ["button", "cancel", "ear", "leave", "ptt", "hangup", "idle", "handoff"]
)
async def test_voice_and_work_rights(transport, end):
    async with contract(transport) as peer:
        h = peer.h
        await peer.request("weather")
        job = await h.runner.started()
        card = h.cards[0]
        match end:
            case "button":
                view = card.kwargs["view"]
                click = SimpleNamespace(
                    user=h.member,
                    message=card,
                    channel_id=h.channel.id,
                    guild_id=h.session.guild.id,
                    response=AsyncMock(),
                )
                await view.cancel.callback(click)
            case "cancel":
                h.session.live.cancel_task(42)
            case "ear":
                await h.session.handle_consent_reaction(42, False)
            case "leave":
                h.session.live.on_member_left(42)
            case "ptt":
                h.rt.on_ptt_removed(42)
                h.consent.revoke_ptt_permit_sync(42)
            case "hangup":
                h.rt.hangup()
            case "idle":
                h.clock.advance(120)
                h.rt.tick()
            case "handoff":
                assert h.rt.on_ptt_released(42)  # Now it only waits for the task.
                h.consent.issue_ptt_permit(43)
                assert h.rt.on_ptt_added(43) == "handoff"
                await wait_until(
                    lambda: (
                        h.rt.status.owner_user_id == 43
                        and h.rt.session is not None
                        and h.rt.session is not peer.window
                    )
                )
        hard = end in {"button", "cancel", "ear", "leave"}
        assert bool(job.abort) == hard
        await h.session.wait_quiescent()
        job.finish()
        await h.gateway.wait_settled()
        assert not peer.replies()
        if hard:
            card.delete.assert_awaited_once()
            card.edit.assert_not_called()
        else:
            card.edit.assert_awaited_once()
            card.delete.assert_not_called()
        assert card.kwargs["view"].is_finished()


@pytest.mark.parametrize("reason", ["busy", "invalid", "denied"])
async def test_safe_refusal(transport, reason, monkeypatch):
    async with contract(transport) as peer:
        if reason == "denied":
            monkeypatch.setattr(Config, "ALLOWED_USER_IDS", frozenset({999}))
        if reason == "busy":
            await peer.request("first")
            job = await peer.h.runner.started()
            peer.h.rt.hangup()
            await peer.h.session.wait_quiescent()
            peer.window = await peer.h.open(43)
        await peer.request("" if reason == "invalid" else "second")
        await wait_until(lambda: peer.replies())
        assert len(peer.h.cards) == int(reason == "busy")
        if reason == "busy":
            job.finish()
        await peer.h.gateway.wait_settled()
        assert len(peer.replies()) == 1


async def test_owner_only_and_synchronous_release(transport):
    async with contract(transport) as peer:
        await peer.request("weather")
        job = await peer.h.runner.started()
        card = peer.h.cards[0]
        view = card.kwargs["view"]
        click = SimpleNamespace(
            user=SimpleNamespace(id=43),
            message=card,
            channel_id=peer.h.channel.id,
            guild_id=peer.h.session.guild.id,
            response=AsyncMock(),
        )
        await view.cancel.callback(click)
        assert not job.abort
        click.response.send_message.assert_awaited_once()
        assert click.response.send_message.await_args.kwargs["ephemeral"]
        assert peer.h.gateway.cancel_task(42)
        assert job.abort and not peer.h.rt.policy.pending_delegations
        await peer.h.gateway.wait_settled()
        assert not peer.replies()


async def test_parallel_cards(transport):
    async with contract(transport, local=False) as peer:
        if peer.server:
            await peer.server.parallel_cards(3)
            await peer.server.wait_frames(5)
            frames = peer.server.frames[1:]
            assert [f["type"] for f in frames] == ["response.item.create"] * 3 + [
                "response.create"
            ]
            assert [f["item"]["call_id"] for f in frames[:-1]] == list("012")
        else:
            peer.window.request(
                *(
                    FunctionCall(str(i), "post_card", {"title": "Card", "body": str(i)})
                    for i in range(3)
                )
            )
            assert await peer.delivered() == ["Posted"] * 3
            assert len(peer.window.responses) == 1
        assert [card.content[-1] for card in peer.h.cards] == list("012")


@pytest.mark.parametrize("end_kind", ["unload", "disconnect", "contended", "replaced"])
async def test_cog_fences_before_yield(transport, end_kind):
    async with contract(transport) as peer:
        h = peer.h
        h.session.ui_manager.standby_message.delete = AsyncMock()
        await peer.request("test")
        job = await h.runner.started()
        cog = VoiceCog(MagicMock(), {})
        ctx = SimpleNamespace(guild=h.session.guild, send=AsyncMock())
        sessions = cog._sessions
        sessions[ctx.guild.id] = h.session
        if end_kind in ("contended", "replaced"):
            lock = cog._session_lock(ctx.guild.id)

            reply_locks = []
            ctx.send.side_effect = lambda message: reply_locks.append(lock.locked())
            await cog.connect_command.callback(cog, ctx)
            assert reply_locks == [False]
            assert "already in a session" in ctx.send.await_args.args[0]
            async with lock:
                end = asyncio.create_task(cog.disconnect_command.callback(cog, ctx))
                await asyncio.sleep(0)
                assert h.session.flags.closed and job.abort == "session_ended"
                job.finish()
                await h.gateway.wait_settled()
                if end_kind == "replaced":
                    successor = MagicMock()
                    sessions[ctx.guild.id] = successor
        else:
            end = asyncio.create_task(
                cog.cog_unload()
                if end_kind == "unload"
                else cog.disconnect_command.callback(cog, ctx)
            )
            job.finish()
        await end
        if end_kind == "replaced":
            assert sessions[ctx.guild.id] is successor
            successor.start_cleanup.assert_not_called()
            await h.session.cleanup()
        assert job.abort == "session_ended" and not peer.replies()
        h.cards[0].edit.assert_not_called()
        h.cards[0].delete.assert_awaited_once()


async def test_amendments_during_card_send(transport):
    async with contract(transport) as peer:
        h = peer.h
        h.sent.clear()
        await peer.request("Paris")
        await asyncio.wait_for(h.sending.wait(), 1)
        await peer.request("Actually Tokyo")
        await peer.request("Also weather")
        assert not h.runner.jobs
        h.sent.set()
        job = await h.runner.started()
        assert (
            job.request.text.index("Paris")
            < job.request.text.index("Actually Tokyo")
            < job.request.text.index("Also weather")
        )
        assert not job.amendments
        job.finish()
        await h.gateway.wait_settled()
        await wait_until(lambda: "Done" in peer.replies())
        assert not h.rt.policy.pending_delegations


@pytest.mark.parametrize("fail", [True, False])
async def test_amendment_during_cold_start(transport, fail):
    async with contract(transport) as peer:
        h = peer.h
        h.runner.configure = lambda job: job.start.clear()
        await peer.request("Paris")
        await wait_until(lambda: h.runner.jobs and h.runner.jobs[0].spawned.is_set())
        job = h.runner.jobs[0]
        waiting = asyncio.Event()
        ready = job.wait_streaming

        async def wait_streaming():
            waiting.set()
            return False if fail else await ready()

        job.wait_streaming = wait_streaming
        await peer.request("Actually Tokyo")
        await asyncio.wait_for(waiting.wait(), 1)
        if fail:
            await asyncio.wait_for(job.done.wait(), 1)
            assert job.abort == "runner_lost"
            replies = await peer.delivered()
            assert any("may have run" in text for text in replies)
            assert not any("Please repeat" in text for text in replies)
            assert "may have run" in h.cards[0].edit.await_args.kwargs["content"]
        else:
            job.start.set()
            await wait_until(lambda: job.amendments)
            assert job.amendments[0].text == "Actually Tokyo"
            job.finish()
            await h.gateway.wait_settled()
            await wait_until(lambda: "Done" in peer.replies())


async def test_queued_refusal_revoked(transport, monkeypatch):
    async with contract(transport) as peer:
        h = peer.h
        h.consent.grant(42)
        await peer.request("hello")
        job = await h.runner.started()
        entered, release = asyncio.Event(), asyncio.Event()
        method = "append_commentary" if peer.server else "submit_tool_outputs"
        send = (
            peer.window.append_commentary
            if peer.server
            else peer.window.submit_tool_outputs
        )

        async def blocked(*args, **kwargs):
            entered.set()
            await release.wait()
            return await send(*args, **kwargs)

        monkeypatch.setattr(peer.window, method, blocked)
        if peer.server:
            await peer.server.send(
                {
                    "type": "session.delegation.created",
                    "offset_ms": 0,
                    "delegation": {"id": "bad", "target": "client"},
                }
            )
        else:
            await peer.request("")
        await asyncio.wait_for(entered.wait(), 1)
        h.consent.revoke_sync(42)
        assert job.abort and not peer.replies()
        release.set()
        await h.gateway.wait_settled()
        assert not peer.replies() and not h.rt.policy.pending_delegations


async def test_hold_expiry_preserves_conversation_not_speech(transport):
    async with contract(transport) as peer:
        h = peer.h
        await peer.request("hello")
        job = await h.runner.started()
        h.clock.advance(119)
        if peer.server:
            await peer.server.send(
                {
                    "type": "session.input_transcript.delta",
                    "event_id": "x",
                    "delta": "active",
                    "start_ms": 119000,
                    "end_ms": 119100,
                }
            )
        else:
            peer.window.emit(
                TranscriptDeltaEvent(
                    peer.window.window_epoch,
                    peer.window.socket_epoch,
                    "user",
                    "active",
                    119000,
                    119100,
                )
            )
        await wait_until(lambda: h.rt.policy.last_activity_at == h.clock())
        h.clock.advance(1)
        h.rt.tick()
        assert h.rt.session is peer.window and not h.rt.policy.pending_delegations
        assert not h.gateway.jobs[42].voice
        job.progress()
        job.finish()
        await h.gateway.wait_settled()
        assert not job.abort and not peer.replies()
        h.cards[0].edit.assert_awaited_once()


async def test_credentials_redacted_on_both_surfaces(transport):
    async with contract(transport) as peer:
        await peer.request("hello")
        job = await peer.h.runner.started()
        result = r'''{"api_key":"sensitive marker", "password": "more \"sensitive\" data", 'access_token': 'sensitive password'} secret="sensitive"'''
        job.result = TaskResult(job.job_id, "completed", result, result)
        job.finish()
        speech = (await peer.delivered())[-1]
        card = peer.h.cards[0].edit.await_args.kwargs["content"]
        for value in (speech, card):
            assert "sensitive" not in value and value.count("redacted") == 4


async def test_access_loss_releases_new_hold(transport, monkeypatch):
    async with contract(transport) as peer:
        h = peer.h
        await peer.request("first")
        job = await h.runner.started()
        monkeypatch.setattr(Config, "ALLOWED_USER_IDS", frozenset({99}))
        await peer.request("second")
        await h.gateway.wait_settled()
        assert job.abort == "access_lost" and not h.rt.policy.pending_delegations
        assert not peer.replies()


async def test_revoke_before_first_request_fences_the_window(transport):
    async with contract(transport) as peer:
        await peer.h.session.handle_consent_reaction(42, False)
        await peer.request("too late")
        await peer.h.gateway.wait_settled()
        assert not peer.h.runner.jobs and not peer.h.cards
        assert not peer.h.rt.policy.pending_delegations and not peer.replies()


async def test_rejected_steer_stops_host_work_immediately(transport):
    async with contract(transport) as peer:
        await peer.request("Paris")
        job = await peer.h.runner.started()
        job.amend = AsyncMock(return_value=False)
        await peer.request("Actually Tokyo")
        await asyncio.wait_for(job.done.wait(), 1)
        assert job.abort == "runner_lost"
        replies = await peer.delivered()
        assert any("may have run" in text for text in replies)
        assert not any("Please repeat" in text for text in replies)
        assert not any("not applied" in text for text in replies)  # It may have been.
        assert "may have run" in peer.h.cards[0].edit.await_args.kwargs["content"]


async def test_ptt_opening_revoke_drops_buffer_and_denies_late_calls(transport):
    async with contract(transport, open_window=False) as peer:
        h = peer.h
        h.consent.grant(42)
        if peer.server:
            entered, release = peer.server.start_received, peer.server.allow_started
            release.clear()
        else:
            entered, release = asyncio.Event(), asyncio.Event()
            original = h.provider.open_window

            async def opening(**kwargs):
                session = await original(**kwargs)
                session.request(FunctionCall("early", "run_task", {"text": "buffered"}))
                entered.set()
                await release.wait()
                return session

            h.provider.open_window = opening

        attempt = asyncio.create_task(h.open())
        try:
            await asyncio.wait_for(entered.wait(), 2)
            assert h.rt.state is LiveWindowState.OPENING
            await h.session.handle_consent_reaction(42, False)
        finally:
            release.set()
            peer.window = await attempt
        assert h.rt.state is LiveWindowState.ACTIVE
        await peer.request("after activation")
        await asyncio.wait_for(h.gateway.wait_settled(), 1)
        assert not h.runner.jobs and not h.cards and not peer.replies()
        assert not h.rt.policy.pending_delegations


async def test_correction_settled_during_pi_spawn(transport, tmp_path, monkeypatch):
    log = tmp_path / "commands"
    code = (
        "import sys,json\n"
        "for line in sys.stdin:\n"
        "    with open(sys.argv[1], 'a') as out: print(json.loads(line)['type'], file=out)\n"
    )
    runner = PiSupervisor(
        PiLaunch(
            (sys.executable, "-c", code, str(log)),
            tmp_path,
            {"HOME": str(tmp_path), "PATH": os.defpath},
        )
    )
    entered, release = threading.Event(), threading.Event()
    create = PiLaunch.create_job_dir

    def stall(launch, job_id):
        entered.set()
        assert release.wait(3)
        return create(launch, job_id)

    monkeypatch.setattr(PiLaunch, "create_job_dir", stall)
    async with contract(transport) as peer:
        h = peer.h
        h.gateway.runner = runner
        try:
            await peer.request("Paris")
            await wait_until(entered.is_set)
            job = h.gateway.jobs[42]
            await peer.request("Actually Tokyo")
            await wait_until(
                lambda: (
                    job.pending
                    and job.pending[0].ready.is_set()
                    and job.serial.locked()
                )
            )
        finally:
            release.set()
        replies = await asyncio.wait_for(peer.delivered(), 2)
        # The prompt never reached Pi, so a retry is safe.
        assert any("Please repeat" in text for text in replies)
        assert not any("may have run" in text for text in replies)
        assert log.read_text().splitlines() == ["clear_queue", "abort"]
        assert not runner.jobs and not (tmp_path / "jobs" / job.id).exists()
