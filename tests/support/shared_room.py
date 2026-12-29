"""A GuildSession with a shared call, three people, a card, and a clock by hand."""

from __future__ import annotations

import asyncio
import discord
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from src.audio.ingress import ScanQueue
from src.bot.session import call_desk, live_controller
from src.bot.tasks import task_board
from src.bot.session.live_call import LiveCall
from tests.support.settings import Scenario
from src.config.config import Config
from tests.support.discord_payload import check_payload
from tests.support.fake_runner import FakeRunner
from tests.support.ingress import tick, write
from tests.support.live_harness import FakeClock
from tests.support.providers import spec
from tests.support.sessions import Click, make_session
from tests.support.shared_call import ALICE, BOB, CAROL, MODELS, HandDrivenMixer, Vendor
from tests.support.stack import VOICE

EAR = Config.REACTION_GRANT_CONSENT
NAMES = {ALICE: "Alice", BOB: "Bob", CAROL: "Carol"}


class HandDrivenWakePool:
    """Listens like the real one, but the test says when the word was heard."""

    def __init__(self, ingress, *, on_detector_failed, **_) -> None:
        self.ingress = ingress
        self.on_detector_failed = on_detector_failed
        self.scans: dict[int, ScanQueue] = {}
        ingress.registry.subscribe(self._revoke)

    def _revoke(self, grant) -> None:
        scan = self.scans.get(grant.user_id)
        if scan is not None and scan.grant is grant:
            self.remove_user(grant.user_id)
        if grant.source == "wake_word" and (
            permit := self.ingress.registry.snapshot.calls.get(grant.user_id)
        ):
            self.add_user(grant.user_id, permit.token)

    def add_user(self, user_id: int, token: int) -> bool:
        grant = self.ingress.registry.snapshot.scanner(user_id)
        if grant is None or grant.token != token:
            return False
        if user_id in self.scans and self.scans[user_id].grant is not grant:
            self.remove_user(user_id)
        if user_id not in self.scans:
            self.scans[user_id] = self.ingress.add_scan(grant)
        return True

    def has_user(self, user_id: int) -> bool:
        return user_id in self.scans

    def remove_user(self, user_id: int) -> None:
        if (scan := self.scans.pop(user_id, None)) is not None:
            self.ingress.remove_scan(scan)

    def deliver(self, scan: ScanQueue, serial: int, heard) -> None:
        """The last check before the session hears of it, as in the real pool."""
        grant = scan.grant
        current = self.scans.get(grant.user_id) is scan
        if current and serial > scan.invalid_through:
            heard(grant.user_id, grant.token, serial, scan.last_at)

    def close(self) -> None:
        self.ingress.registry.unsubscribe(self._revoke)
        for user_id in tuple(self.scans):
            self.remove_user(user_id)


class Room:
    """What people do in Discord, and what they get to see and hear."""

    @classmethod
    async def open(
        cls,
        monkeypatch,
        name="openai-live",
        *,
        owner=None,
        tasks=False,
        rejoin=None,
        board=None,
    ) -> Room:
        room = cls()
        room.clock = rejoin.clock if rejoin else FakeClock()
        monkeypatch.setattr(Scenario, "LIVE_READY_CUE", True)
        monkeypatch.setattr(live_controller, "CallMixer", HandDrivenMixer)
        monkeypatch.setattr(live_controller, "WakeWordPool", HandDrivenWakePool)
        monkeypatch.setattr(HandDrivenMixer, "start", lambda self: None)
        monkeypatch.setattr(
            call_desk,
            "LiveCall",
            lambda **kw: LiveCall(tick_interval_s=None, **kw),
        )
        room.vendors = []
        room.session = session = await make_session(
            MagicMock(),
            task_owner_id=owner,
            clock=room.clock,
            board=rejoin.session.board if rejoin else board,
        )
        coord = session.ai_coordinator
        for model in MODELS:
            make = partial(room.vendor_of, model)
            coord.provider_specs[model] = spec(model, factory=make)
        await session.bot_state.set_active_ai_provider_name(name)
        room.people = {
            uid: SimpleNamespace(
                id=uid, display_name=who, name=who, roles=[], bot=False
            )
            for uid, who in NAMES.items()
        }
        session.guild.get_member = room.people.get
        room.channel = SimpleNamespace(id=7, voice_states=dict.fromkeys(NAMES))
        session.voice_connection.current_channel.return_value = room.channel
        output = session.voice_connection.audio_playback_manager
        output.start = output.prewarm_cue = lambda *_: None
        room.cues = []
        room.cue_plays = True

        def overlay_cue(name) -> bool:
            if room.cue_plays:
                room.cues.append(name)
            return room.cue_plays

        output.overlay_cue = overlay_cue
        room.text = MagicMock(
            spec=discord.TextChannel, id=8, parent_id=None, guild=session.guild
        )
        room.thread_factory = None
        room.cards = []
        room.tasks = []
        room.text.send = AsyncMock(side_effect=room.post)
        room.ctx = SimpleNamespace(
            send=AsyncMock(), channel=room.text, author=room.people[1]
        )
        coord.active_ai_service_manager = room.vendor_of(name)
        if tasks:
            monkeypatch.setattr(task_board, "PiSupervisor", FakeRunner)
            session.board.runner = FakeRunner(MagicMock())
        room.seq = 0
        room.lit = {EAR: set()}  # The reactions on the card.
        room.discord = asyncio.Event()  # Cleared: it takes our answers late.
        room.discord.set()
        await session.switcher.initialize_capture(room.ctx)  # type: ignore[arg-type]
        assert await session.ui_manager.create(room.text)
        session.ui_manager.start()
        return room

    def vendor_of(self, model: str, **_) -> Vendor:
        vendor = Vendor(self.session.consent_registry, model)
        self.vendors.append(vendor)
        self._remember()
        return vendor

    async def post(self, content, *, view=None, **kwargs):
        check_payload(content, **kwargs)
        card = MagicMock(
            id=100 + len(self.cards) + len(self.tasks), content=content, view=view
        )
        card.created_at = discord.utils.utcnow()
        card.edited_at = None
        card.attachments = [kwargs["file"]] if kwargs.get("file") else []
        card.embeds = [kwargs["embed"]] if kwargs.get("embed") else []
        card.jump_url = f"https://discord.com/channels/1/8/{card.id}"
        card.reply = AsyncMock(side_effect=self.post)
        card.channel = self.text
        card.create_thread = AsyncMock(
            side_effect=self.thread_factory or PermissionError
        )

        async def edit(*, content, **_):
            check_payload(content, **{k: v for k, v in _.items() if k != "view"})
            card.content = content
            card.edited_at = discord.utils.utcnow()
            if "attachments" in _:
                card.attachments = _["attachments"]
            if "view" in _:
                card.view = _["view"]
            return card

        card.edit = AsyncMock(side_effect=edit)
        card.delete = AsyncMock()
        card.reactions = []
        card.add_reaction = AsyncMock(side_effect=card.reactions.append)
        card.remove_reaction = AsyncMock(
            side_effect=lambda emoji, _: card.reactions.remove(emoji)
        )
        (self.tasks if "allowed_mentions" in kwargs else self.cards).append(card)
        return card

    @property
    def vendor(self) -> Vendor:
        return self.vendors[-1]

    @property
    def call(self) -> LiveCall:
        return self.session.live.desk.call

    @property
    def inside(self) -> set[int]:
        return {p.user_id for p in self.call.status.people}

    @property
    def card(self) -> str:
        """What Discord shows now: the last text that was posted or edited."""
        return self.cards[-1].content

    @property
    def listed(self) -> str:
        """The line of the card that says who is in the call."""
        return next(
            (
                line
                for line in self.card.splitlines()
                if line.startswith(("**Mics in", "**Waiting:", "**Still in:"))
            ),
            "",
        )

    @property
    def told(self) -> list[str]:
        """Everything posted in the channel."""
        return [c.args[0] for c in self.session.notices.send_notice.await_args_list]

    async def settle(self) -> None:
        for _ in range(20):
            await asyncio.sleep(0)

    def _check(self, uid, text) -> None:
        """What a person reads must be true when it is sent."""
        call = self.session.live.desk.call if self.session.live.desk else None
        people = call.status.people if call is not None else ()
        heard = any(p.user_id == uid and p.connected for p in people)
        inside = any(p.user_id == uid for p in people)
        if text.startswith(("You’re in.", "Still in.")):
            assert heard and not self.session.flags.deafened, text
        elif "Reconnecting." in text:
            assert inside, text
        elif "earlier click" not in text and "server-deafened" not in text:
            assert not inside, text

    def new_click(self, uid) -> Click:
        click = Click(self.people[uid])

        async def late(*_, **__):
            await self.discord.wait()

        async def read(text, **_):
            self._check(uid, text)

        click.response.defer.side_effect = late
        click.response.send_message.side_effect = read
        click.followup.send.side_effect = read
        return click

    async def click(self, uid, label="Join", card=None) -> Click:
        click = self.new_click(uid)
        task = asyncio.create_task(click.press(card or self.cards[-1], label))
        click.task = task
        await self.settle()
        if task.done():
            task.result()
        self._remember()
        return click

    async def ear(self, uid, on=True) -> None:
        (self.lit[EAR].add if on else self.lit[EAR].discard)(uid)
        await self.session.handle_consent_reaction(uid, on, self.people[uid])

    async def say_alexa(self, uid) -> None:
        """The detector heard it, if it listens to this person."""
        live = self.session.live
        await self.talk(uid, frames=2)
        pool = live.wake_pool
        if pool is not None and pool.has_user(uid):
            scan = pool.scans[uid]
            grant = scan.grant
            live.on_wake_detected(uid, grant.token, scan.serial, scan.last_at)
        self._remember()
        await self.settle()

    async def said_alexa(self, uid):
        """They said it, but the detector answers only when the result is awaited."""
        await self.ear(uid)
        await self.talk(uid, frames=2)
        live = self.session.live
        pool = live.wake_pool
        scan, serial = pool.scans[uid], pool.scans[uid].serial

        async def recognized() -> None:
            pool.deliver(scan, serial, live.on_wake_detected)
            self._remember()
            await self.settle()

        return recognized

    def _remember(self) -> None:
        for vendor in self.vendors:
            for permit in self.session.consent_registry.snapshot.calls.values():
                vendor.whose[permit.token] = permit.user_id

    async def talk(self, *uids, frames=16) -> None:
        live = self.session.live
        for _ in range(frames):
            self.seq += 1
            for uid in uids:
                if live.ingress is not None:
                    sound = VOICE[self.seq % len(VOICE)]
                    write(live.ingress, self.seq, uid=uid, ssrc=uid, sound=sound)
            if live.mixer is not None:
                tick(live.mixer)
            self.clock.advance(0.02)
        await self.settle()

    async def let(self, seconds: float) -> None:
        while seconds > 0:
            self.clock.advance(min(1.0, seconds))
            if self.session.live.desk is not None:
                self.call.tick()
            seconds -= 1.0
        await self.settle()

    async def command(self, uid, do) -> str:
        ctx = SimpleNamespace(
            send=AsyncMock(), author=self.people[uid], channel=self.text
        )
        await do(ctx)
        await self.settle()
        return ctx.send.await_args.args[0]

    async def leave_voice(self, uid, *, back=False) -> None:
        there = SimpleNamespace(channel=self.channel)
        gone = SimpleNamespace(channel=None)
        if back:
            self.channel.voice_states[uid] = None
            before, after = gone, there
        else:
            self.channel.voice_states.pop(uid, None)
            before, after = there, gone
        await self.session.handle_member_voice_update(self.people[uid], before, after)

    async def close(self) -> None:
        for vendor in self.vendors:
            vendor.may_open.set()
            vendor.may_close.set()
        await self.session.cleanup()
        await self.session.board.aclose()
        for vendor in self.vendors:
            assert not vendor.violations and not vendor.connected
        assert not self.session.consent_registry.snapshot.calls
