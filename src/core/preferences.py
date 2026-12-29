from dataclasses import dataclass

from src.core.tasks import DelegationMode


@dataclass(frozen=True, slots=True)
class SessionPreferences:
    provider_name: str
    delegation_mode: DelegationMode = "cloud"
