"""Why a call did not start or broke off, in words for the channel."""

from __future__ import annotations

from src.ai_services.registry import ProviderSpec
from src.utils.safe_log import safe_code

ASK_AGAIN = "If you got no answer, ask again."
_BAD_COMMAND = "{vendor} rejected a command from the bot"
_TOOL_RESULT = "a background tool result was missing"
# Codes documented for Live sessions; no vendor publishes a full list.
_CALL_ERRORS = {
    "rate_limit_exceeded": "{vendor} is rate-limiting requests",
    "slow_down": "{vendor} is rate-limiting requests",
    "insufficient_quota": "the {vendor} account is out of quota",
    "credit_balance_exhausted": "the {vendor} account is out of credit",
    "server_error": "{vendor} had a server problem",
    "server_is_overloaded": "{vendor} is overloaded",
    "tool_outputs_required": _TOOL_RESULT,
    "function_call_outputs_required": _TOOL_RESULT,
    "responses_validation_failed": "{vendor} rejected the background model's settings",
    "invalid_request_error": _BAD_COMMAND,
    "unknown_parameter": _BAD_COMMAND,
    "immutable_field_update": _BAD_COMMAND,
}
_OPEN_ERRORS = {
    "auth": "{vendor} denied access; check {key} and permissions",
    "not_found": "{vendor} couldn't find the requested resource; check {model}",
    "rate_limited": "{vendor} is rate-limiting or the account is out of quota",
    "timeout": "connecting to {vendor} timed out",
    "config": "check the model settings",
    "storage": "{vendor} reported storage ON despite our request for OFF; no audio was sent",
}


def vendor_name(spec: ProviderSpec | None) -> str:
    return spec.vendor_label if spec else "the AI provider"


def open_error(category: str, spec: ProviderSpec | None) -> str:
    """`category` is ours, see `open_errors.py`."""
    return _OPEN_ERRORS.get(category, "couldn't reach {vendor}").format(
        vendor=vendor_name(spec),
        key=f"`{spec.key_env}`" if spec else "the provider API key",
        model=f"`{spec.model_env}`" if spec else "the model setting",
    )


def call_error(code: object, spec: ProviderSpec | None) -> str:
    """The end of a sentence. `code` comes from the vendor."""
    vendor = vendor_name(spec)
    code = safe_code(code, "error")
    if code == "error":
        return f"{vendor} gave no error code"
    if reason := _CALL_ERRORS.get(code):
        return f"{reason.format(vendor=vendor)} (`{code}`)"
    return f"{vendor} reported `{code}`"
