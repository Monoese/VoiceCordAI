"""The application's own errors. Their text is ours, so it may be shown and logged."""

# EX_CONFIG: only a person can fix it, so a service manager should not restart us.
EXIT_CONFIG = 78


class VoiceCordAIError(Exception):
    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class ConfigurationError(VoiceCordAIError):
    """A setting is missing or wrong."""


class AudioProcessingError(VoiceCordAIError):
    """Audio has a format we cannot process."""


class AIConnectionError(VoiceCordAIError):
    """An AI service could not be reached or refused the connection.

    `status_code` keeps the HTTP status of a vendor error whose text we drop, and
    `code` the vendor's own code for it.
    """

    status_code: int | None = None
    transient: bool = (
        False  # Explicit adapter evidence, not a default for connection failures.
    )

    def __init__(self, message: str, *, code: str | None = None):
        super().__init__(message)
        self.code = code


class StateTransitionError(VoiceCordAIError):
    """The session cannot go from its state to the requested one."""
