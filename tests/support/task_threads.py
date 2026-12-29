"""Thread creation and delivery through discord.py shaped objects."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import discord


def threads(room, *, fail=False, existing=None):
    guild = room.session.guild
    room.text.type = discord.ChannelType.text
    created = existing if existing is not None else {}
    guild.get_channel_or_thread = lambda n: (
        room.text if n == room.text.id else created.get(n)
    )
    guild.get_thread = created.get
    guild.fetch_channel = AsyncMock(side_effect=created.__getitem__)

    async def create(**kwargs):
        if fail:
            raise discord.Forbidden(SimpleNamespace(status=403, reason=""), "no")
        card = room.tasks[-1]
        thread = MagicMock(
            spec=discord.Thread,
            id=card.id,
            guild=guild,
            archived=False,
            parent_id=room.text.id,
        )
        thread.posts = []

        async def send(content, **kw):
            msg = await room.post(content, **kw)
            msg.channel = thread
            msg.jump_url = f"https://discord.com/channels/1/{thread.id}/{msg.id}"
            thread.posts.append(msg)
            return msg

        thread.send = AsyncMock(side_effect=send)
        thread.edit = AsyncMock(return_value=thread)
        created[thread.id] = thread
        return thread

    room.thread_factory = create
    return created


def message(room, channel, content, mid, target=None, uid=None):
    return SimpleNamespace(
        guild=room.session.guild,
        channel=channel,
        author=room.people[uid or next(iter(room.people))],
        id=mid,
        created_at=discord.utils.utcnow(),
        content=content,
        jump_url=f"https://discord.com/channels/1/{channel.id}/{mid}",
        embeds=[],
        message_snapshots=[],
        attachments=[],
        webhook_id=None,
        type=discord.MessageType.reply if target else discord.MessageType.default,
        reference=SimpleNamespace(
            type=discord.MessageReferenceType.default, message_id=target, resolved=None
        )
        if target
        else None,
        add_reaction=AsyncMock(),
        remove_reaction=AsyncMock(),
        reply=AsyncMock(),
    )
