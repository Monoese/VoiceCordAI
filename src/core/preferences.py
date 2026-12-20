from dataclasses import dataclass, replace
from typing import Self

from src.core.tasks import DelegationMode


@dataclass(frozen=True, slots=True)
class SessionPreferences:
    provider_name: str
    delegation_mode: DelegationMode = "cloud"

    def with_changes(
        self,
        *,
        provider_name: str | None = None,
        delegation_mode: DelegationMode | None = None,
    ) -> Self:
        return replace(
            self,
            provider_name=provider_name or self.provider_name,
            delegation_mode=delegation_mode or self.delegation_mode,
        )
