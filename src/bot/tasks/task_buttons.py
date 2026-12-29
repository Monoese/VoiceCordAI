"""Only one dynamic template; dispatch back to the exact, still-live button."""

import re
from typing import TYPE_CHECKING, Any, Self, cast

import discord
from discord.ext import commands

from src.bot.session.notices import RECEIPT_S
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

if TYPE_CHECKING:
    from src.bot.cogs.voice_cog import VoiceCog

logger = get_logger(__name__)


async def expired(interaction: discord.Interaction, key: str) -> None:
    text = (
        "That question is closed."
        if key.split(":")[1] in ("answer", "skip")
        else "That task button has expired."
    )
    await interaction.response.send_message(
        text, ephemeral=True, delete_after=RECEIPT_S
    )


class TaskButton(
    discord.ui.DynamicItem[discord.ui.Button],
    template=r"task:(?:Run|Reject|Cancel|answer|skip|continue|keep|stop):[a-zA-Z0-9_-]{1,12}:[0-9]{1,2}:[0-9a-f]{32}(?::[1-5])?",
):
    @property
    def label(self) -> str | None:
        return self.item.label

    @classmethod
    async def from_custom_id(
        cls,
        interaction: discord.Interaction,
        item: discord.ui.Item[Any],
        match: re.Match[str],
        /,
    ) -> Self:
        return cls(cast(discord.ui.Button, item))

    async def callback(self, interaction: discord.Interaction) -> None:
        try:
            if isinstance(self.view, TaskView):
                await self.item.callback(interaction)
                return
            client = cast(commands.Bot, interaction.client)
            cog = cast("VoiceCog | None", client.get_cog("VoiceCog"))
            if cog:
                await cog.task_button(self.custom_id, interaction)
            else:
                await expired(interaction, self.custom_id)
        except Exception as exc:
            log_unexpected(logger, "Task button unavailable", exc=exc)


class TaskView(discord.ui.View):
    def dynamic(self) -> None:
        # Keep the decorated callbacks, never register them as regular items.
        items = self.children
        self.clear_items()
        for item in items:
            assert isinstance(item, discord.ui.Button)
            self.add_item(TaskButton(item))

    async def dispatch(self, key: str, interaction: discord.Interaction) -> bool:
        for item in self.children:
            if isinstance(item, TaskButton) and item.custom_id == key:
                await item.item.callback(interaction)
                return True
        return False
