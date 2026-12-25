"""
Custom exception hierarchy for VoiceCordAI application.

This module defines a structured exception hierarchy to replace generic exceptions
throughout the codebase, making error handling more precise and maintainable.
"""


class VoiceCordAIError(Exception):
    """Base exception for all VoiceCordAI application-specific errors."""

    def __init__(
        self,
        message: str,
        error_code: str | None = None,
        original_error: Exception | None = None,
    ):
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.original_error = original_error

    def __str__(self) -> str:
        if self.error_code:
            return f"[{self.error_code}] {self.message}"
        return self.message


class ConfigurationError(VoiceCordAIError):
    """Raised when there are configuration-related errors."""

    pass


class AudioProcessingError(VoiceCordAIError):
    """Raised when audio processing operations fail."""

    pass


class AIServiceError(VoiceCordAIError):
    """Base exception for AI service-related errors."""

    pass


class AIConnectionError(AIServiceError):
    """Raised when AI service connection fails.

    `status_code` keeps the HTTP status of a vendor error whose text we drop.
    """

    status_code: int | None = None


class AIAuthenticationError(AIServiceError):
    """Raised when AI service authentication fails."""

    pass


class AIModelError(AIServiceError):
    """Raised when AI model operations fail."""

    pass


class DiscordBotError(VoiceCordAIError):
    """Base exception for Discord bot-related errors."""

    pass


class SessionError(DiscordBotError):
    """Raised when guild session operations fail."""

    pass


class StateTransitionError(VoiceCordAIError):
    """Raised when an invalid state transition is attempted."""

    pass
