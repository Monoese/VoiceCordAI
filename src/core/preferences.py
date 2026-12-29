"""One declaration per guild setting. The model default depends on host keys."""

from dataclasses import dataclass, field, fields

from src.core.access import AccessPolicy
from src.core.tasks import DELEGATION_MODES, DelegationMode


def setting[T](
    default: T, group: str, *, choices: tuple[str, ...] = (), maximum: int = 0
) -> T:
    return field(
        default=default,
        metadata=dict(
            group=group,
            choices=choices,
            maximum=maximum,
            owner=group in {"Pi", "Access"},
        ),
    )


@dataclass(frozen=True)
class GuildSettings:
    AI_SERVICE_PROVIDER: str = setting("", "Set")
    DELEGATION_MODE: str = setting("cloud", "Set", choices=DELEGATION_MODES)
    LIVE_VOICE: str = setting("marin", "Voice")
    GEMINI_LIVE_VOICE: str = setting("Kore", "Voice")
    STYLE: str = setting(
        "Natural", "Voice", choices=("Natural", "Shorter", "More detailed")
    )
    LIVE_READY_CUE: bool = setting(True, "Voice")
    LIVE_ENABLE_WEB_SEARCH: bool = setting(True, "Voice")
    LIVE_WINDOW_IDLE_SECONDS: float = setting(30.0, "Auto-leave", maximum=300)
    LIVE_NO_REPLY_SECONDS: float = setting(60.0, "Auto-leave", maximum=300)
    LIVE_BUTTON_IDLE_SECONDS: float = setting(900.0, "Auto-leave", maximum=7200)
    LIVE_BUTTON_NO_REPLY_SECONDS: float = setting(1800.0, "Auto-leave", maximum=7200)
    TASK_APPROVAL: str = setting("off", "Pi", choices=("off", "owner"))
    TASK_CARD_CHANNEL: int | None = setting(None, "Pi", maximum=2**64 - 1)
    PI_MAX_JOBS_PER_GUILD: int = setting(3, "Pi", maximum=4)
    ACCESS: AccessPolicy = setting(AccessPolicy(), "Access")

    def instructions(self, system: str) -> str:
        extra = {
            "Shorter": "Keep answers especially short.",
            "More detailed": "Give more detail when answering.",
        }.get(self.STYLE)
        return f"{system}\n{extra}" if extra else system


SETTINGS = {item.name: item for item in fields(GuildSettings)}


@dataclass(frozen=True, slots=True)
class SessionPreferences:
    provider_name: str
    delegation_mode: DelegationMode = "cloud"
    settings: GuildSettings = GuildSettings()
