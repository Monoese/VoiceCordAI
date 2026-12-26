from dataclasses import dataclass

from src.core.tasks import DelegationMode


@dataclass(frozen=True, slots=True)
class SessionPreferences:
    provider_name: str
    requested_mode: DelegationMode = "cloud"
    local_supported: bool = True

    @property
    def delegation_mode(self) -> DelegationMode:
        return self.requested_mode if self.local_supported else "cloud"
