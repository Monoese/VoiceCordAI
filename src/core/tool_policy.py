"""Pure authorization. Callers supply fresh roles and access policy at each boundary."""

from dataclasses import dataclass
from typing import Literal, get_args

from src.core.access import AccessPolicy, Action
from src.core.tasks import Principal

Capability = Literal["run_task", "steer", "follow_up", "post_card", "publish_result"]
type Decision = Literal["allow", "deny", "confirm"]


@dataclass(frozen=True, slots=True)
class ToolPolicy:
    access: AccessPolicy
    denied: frozenset[Capability] = frozenset()


def authorize(
    principal: Principal, capability: Capability, policy: ToolPolicy
) -> Decision:
    if capability not in get_args(Capability) or capability in policy.denied:
        return "deny"
    # Role membership can grant voice access, never host execution or its results.
    if (
        capability != "post_card"
        and principal.user_id not in policy.access.allowed_user_ids
    ):
        return "deny"
    return (
        "allow"
        if policy.access.allows_ids(
            principal.user_id, principal.role_ids, Action.INTERACT
        )
        else "deny"
    )
