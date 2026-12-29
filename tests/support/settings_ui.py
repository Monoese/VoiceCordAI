"""Real command and serialized Discord controls with no Discord I/O."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

from tests.support.commands import Menu


def click(guild, uid):
    request = Menu(SimpleNamespace(id=uid))
    request.guild_id = guild.id
    request.guild = guild
    request.response.send_modal = AsyncMock()
    return request


def view(request):
    call = request.followup.send.await_args or request.response.send_message.await_args
    return call.kwargs.get("view")


async def panel(bot, guild, uid):
    request = click(guild, uid)
    await request.invoke(bot, guild, "settings")
    return request


async def press(request, label, *, guild=None, uid=None):
    action = click(guild or request.guild, uid or request.user.id)
    await action.press(SimpleNamespace(view=view(request)), label)
    return action


async def form(request, label):
    opened = await press(request, label)
    modal = opened.response.send_modal.await_args.args[0]
    assert modal.timeout and len(modal.to_components()) <= 5
    return modal


def components(modal):
    return {
        row["component"]["custom_id"]: row["component"]
        for row in modal.to_components()
        if row["type"] == 18
    }


async def submit(request, modal, *, uid=None, guild=None, action=None, **changes):
    action = action or click(guild or request.guild, uid or request.user.id)
    items = []
    for name, field in components(modal).items():
        item = dict(type=field["type"], custom_id=name)
        if field["type"] == 4:
            item["value"] = changes.pop(name, field.get("value", ""))
        else:
            values = [o["value"] for o in field.get("options", []) if o.get("default")]
            values.extend(str(o["id"]) for o in field.get("default_values", []))
            item["values"] = list(map(str, changes.pop(name, values)))
        items.append(dict(type=18, component=item))
    assert not changes
    action.data = dict(custom_id=modal.custom_id, components=items)
    await modal.on_submit(action)
    return action
