"""A lit 👂 can be missing in the ledger, after an outage or a refused click.

Its removal is a withdrawal all the same.
"""

from unittest.mock import AsyncMock

import pytest

from src.ai_services.events import TranscriptDeltaEvent
from src.bot.session.live_policy import LiveWindowState as S
from tests.support.fake_runner import TaskHarness

pytestmark = pytest.mark.asyncio
ALICE, BOB = 42, 43


class Room:
    async def __aenter__(self):
        self.h = TaskHarness(local=False)
        self.h.session.conversation_memory.scope = "channel"
        self.h.session.ui_manager.restore_reactions = AsyncMock()
        return self

    async def __aexit__(self, *exc):
        await self.h.close()

    def say(self, text):
        rt = self.h.rt
        epochs = rt.window_epoch, rt.session.socket_epoch
        rt.session.emit(TranscriptDeltaEvent(*epochs, "user", text, None, None))

    async def end(self, user_id):
        self.h.rt.hangup()
        await self.h.session.wait_quiescent()
        self.h.consent.revoke_ptt_permit_sync(user_id)

    async def withdraw(self, how):
        if how == "one":
            await self.h.session.handle_consent_reaction(ALICE, False)
        else:
            await self.h.session.handle_reactions_cleared("consent")

    @property
    def remembered(self):
        memory, guild = self.h.session.conversation_memory, self.h.session.guild
        key = memory.key_for(guild.id, user_id=BOB, channel_id=self.h.voice.id)
        entry = memory.entry(key)
        return [m.text for m in entry.messages] if entry else []


@pytest.mark.parametrize("how", ["one", "all"])
@pytest.mark.parametrize("when", ["during", "after", "granted again"])
async def test_nothing_is_kept_of_the_call(how, when):
    async with Room() as room:
        await room.h.open(ALICE)
        room.say("before")
        if when != "after":
            await room.withdraw(how)
            assert room.h.rt.state is S.ACTIVE  # Alice still holds 🎙️.
            room.say("after")
        if when == "granted again":
            await room.h.session.handle_consent_reaction(ALICE, True)
        await room.end(ALICE)
        if when == "after":
            assert room.remembered == ["before"]
            await room.withdraw(how)
        assert room.remembered == []


@pytest.mark.parametrize("how", ["one", "all"])
async def test_a_call_that_uses_the_words_ends(how):
    async with Room() as room:
        await room.h.open(ALICE)
        room.say("secret")
        await room.end(ALICE)
        await room.h.open(BOB)
        await room.withdraw(how)
        await room.h.session.wait_quiescent()
        assert room.h.rt.state is S.STANDBY
        assert room.h.rt.status.last_close_reason == "consent_revoked"
        assert room.remembered == []


async def test_someone_who_said_nothing_cannot_erase_the_words_of_another():
    async with Room() as room:
        await room.h.open(BOB)
        room.say("kept")
        await room.withdraw("one")  # Alice took no part in this call.
        await room.end(BOB)
        assert room.remembered == ["kept"]
