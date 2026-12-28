"""What discord.py really sends for a call, so that a fake channel can be as strict."""

from typing import Any

from discord.http import handle_message_parameters


def check_payload(content: str | None = None, **kwargs: Any) -> None:
    """Without Attach Files, Discord refuses a request that names attachments, even none."""
    for ours in ("suppress_embeds", "suppress", "delete_after"):
        kwargs.pop(ours, None)
    with handle_message_parameters(content=content, **kwargs) as params:
        if not params.files:
            assert "attachments" not in (params.payload or {})
