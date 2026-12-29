"""Standalone sessions opt into a shared test scenario, not host settings."""

from src.bot.settings import GuildConfig
from src.core.access import AccessPolicy
from src.core.preferences import SETTINGS, GuildSettings


class Scenario(GuildSettings):
    AI_SERVICE_PROVIDER = "openai-live"
    ALLOWED_USER_IDS = frozenset()
    ALLOWED_ROLE_IDS = frozenset()


class OfflineGuild(GuildConfig):
    """No disk in the session harness. Storage tests use the real VoiceCog."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.saved = {}
        self.snapshot = None

    @property
    def current(self):
        roles, users = (
            frozenset(Scenario.ALLOWED_ROLE_IDS),
            frozenset(Scenario.ALLOWED_USER_IDS),
        )
        values = {name: getattr(Scenario, name) for name in SETTINGS}
        values["ACCESS"] = AccessPolicy(
            roles, users, "list" if roles or users else "open"
        )
        values.update(self.saved)
        current = GuildSettings(**values)
        if current != self.snapshot:
            self.snapshot = current
        return self.snapshot

    @current.setter
    def current(self, value):
        self.saved = vars(value).copy()

    @property
    def pi_allowed(self):
        return self.current.ACCESS.is_restricted

    async def save(self, actor, changes, *, valid=lambda: True, **kwargs):
        if not valid() or not self.allows(actor):
            return "Access changed."
        self.saved.update(changes)
