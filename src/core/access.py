"""Role/user access policy for bot control and voice interaction.

Pure layer-0 domain logic: it sees members only through the small structural
protocols below, so it never imports `discord` or `src.config`.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol


class Action(StrEnum):
    """What a member is trying to do."""

    CONTROL = "control"  # /connect, /disconnect, /set, /hangup
    INTERACT = "interact"  # consent and PTT reactions, wake word and voice capture


class RoleLike(Protocol):
    @property
    def id(self) -> int: ...


class MemberLike(Protocol):
    @property
    def id(self) -> int: ...

    @property
    def roles(self) -> Iterable[RoleLike]: ...


@dataclass(frozen=True, slots=True)
class AccessPolicy:
    """Allow-lists of Discord role and user IDs. Both empty means unrestricted.

    Every action currently shares the same allow-lists; `Action` is passed so
    per-action rules can be added without touching call sites.
    """

    allowed_role_ids: frozenset[int] = frozenset()
    allowed_user_ids: frozenset[int] = frozenset()

    @property
    def is_restricted(self) -> bool:
        return bool(self.allowed_role_ids or self.allowed_user_ids)

    def is_allowed(
        self,
        member: MemberLike | None,
        action: Action,
        *,
        user_id: int | None = None,
    ) -> bool:
        """Open when unrestricted; otherwise fail closed unless an ID matches.

        `user_id` identifies the caller when no member (and so no roles) is
        known, for example a DM author or an uncached reaction user.
        """
        if not self.is_restricted:
            return True
        uid = member.id if member is not None else user_id
        roles = (
            frozenset(role.id for role in member.roles)
            if member is not None
            and self.allowed_role_ids
            and uid not in self.allowed_user_ids
            else frozenset()
        )
        return self.allows_ids(uid, roles, action)

    def allows_ids(
        self, user_id: int | None, role_ids: frozenset[int], action: Action
    ) -> bool:
        return (
            not self.is_restricted
            or user_id in self.allowed_user_ids
            or not self.allowed_role_ids.isdisjoint(role_ids)
        )
