"""
Application configuration module.

This module defines the Config class, which centralizes all
application-wide settings, such as API keys, server URLs,
audio processing parameters, and logging configurations.
It loads values from environment variables and provides
validation for required settings.
"""

import logging
import math
import os
from pathlib import Path

from dotenv import load_dotenv

from src.exceptions import ConfigurationError

load_dotenv()

_BASE_DIR = Path(__file__).resolve().parents[2]
_DEFAULT_SYSTEM_INSTRUCTION = (
    "You are a friendly voice assistant in a Discord voice channel. "
    "Keep spoken answers short and conversational, one to three sentences unless asked for more. "
    "Before you search the web or use a tool, briefly say you're checking. "
    "Never use markdown, lists or emoji: everything you say is spoken aloud."
)


def _resolve_path(value: str | None, default: Path) -> Path:
    if not value or not value.strip():
        return default
    path = Path(value.strip())
    return _BASE_DIR / path


def parse_positive_float_env(
    name: str, default: str, *, max_value: float | None = None
) -> float:
    """Parse a finite, positive number from the environment.

    Raises:
        ConfigurationError: naming `name` when the value is not numeric, not
            finite, not greater than zero, or greater than `max_value`.
    """
    message = f"{name} must be a finite number greater than zero."
    if max_value is not None:
        message = (
            f"{name} must be a finite number greater than zero "
            f"and at most {max_value:g}."
        )
    try:
        value = float(os.getenv(name, default))
    except ValueError as exc:
        raise ConfigurationError(message) from exc
    if not math.isfinite(value) or value <= 0:
        raise ConfigurationError(message)
    if max_value is not None and value > max_value:
        raise ConfigurationError(message)
    return value


def parse_positive_int_env(
    name: str, default: str, *, max_value: int | None = None
) -> int:
    """Parse a positive integer from the environment."""
    message = f"{name} must be an integer greater than zero."
    if max_value is not None:
        message = f"{name} must be an integer between 1 and {max_value}."
    raw = os.getenv(name, default).strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigurationError(message) from exc
    if value <= 0 or (max_value is not None and value > max_value):
        raise ConfigurationError(message)
    return value


# Backward-compatible private alias.
_parse_positive_float_env = parse_positive_float_env


def samples_for_ms(sample_rate: int, duration_ms: int) -> int:
    """Samples per channel in `duration_ms` of audio at `sample_rate`."""
    samples, remainder = divmod(sample_rate * duration_ms, 1000)
    if remainder:
        raise ValueError(
            f"{duration_ms} ms is not a whole number of samples at {sample_rate} Hz."
        )
    return samples


def bytes_for_ms(
    sample_rate: int, channels: int, duration_ms: int, sample_width: int = 2
) -> int:
    """Bytes of interleaved PCM in `duration_ms` for the given format."""
    return samples_for_ms(sample_rate, duration_ms) * channels * sample_width


def _is_positive_int(value: object) -> bool:
    return type(value) is int and value > 0


def parse_log_level(name: str, value: int | str) -> int:
    """Resolve a registered logging level by name or numeric value."""
    levels = logging.getLevelNamesMapping()
    if isinstance(value, str) and value.upper() in levels:
        return levels[value.upper()]
    if type(value) is int and value in levels.values():
        return value
    raise ConfigurationError(f"Invalid {name} logging level: {value!r}")


class Config:
    """
    Centralized configuration settings for the application.

    This class holds all static configuration parameters, loaded primarily
    from environment variables. It includes settings for API keys,
    server connections, audio processing, bot behavior, and logging.
    The `validate` method ensures that critical configurations are present.
    """

    # Supported AI service providers
    PROVIDER_KEY_ENV = {
        "openai": "OPENAI_API_KEY",
        "openai-live": "OPENAI_API_KEY",
        "gemini": "GEMINI_API_KEY",
        "gemini-live": "GEMINI_API_KEY",
    }
    SUPPORTED_AI_PROVIDERS: frozenset[str] = frozenset(PROVIDER_KEY_ENV)

    BASE_DIR: Path = _BASE_DIR

    # --- Core Bot Settings ---
    DISCORD_TOKEN: str | None = os.getenv("DISCORD_TOKEN")
    COMMAND_PREFIX: str = os.getenv("COMMAND_PREFIX", "/")  # Prefix for bot commands
    AI_SERVICE_PROVIDER: str = os.getenv("AI_SERVICE_PROVIDER", "openai").lower()
    CHECK_LATEST_MODELS: bool = os.getenv("CHECK_LATEST_MODELS", "1") == "1"

    # --- Voice & Connection Settings ---
    AI_SERVICE_CONNECTION_TIMEOUT: float = 30.0  # Timeout for AI service connections
    # Leave the voice channel after it has had no human members for this long.
    EMPTY_CHANNEL_TIMEOUT_SECONDS: float = parse_positive_float_env(
        "EMPTY_CHANNEL_TIMEOUT_SECONDS", "300"
    )

    # --- UI/UX Settings ---
    REACTION_GRANT_CONSENT: str = os.getenv("REACTION_GRANT_CONSENT", "👂")
    REACTION_TRIGGER_PTT: str = os.getenv("REACTION_TRIGGER_PTT", "🎙️")

    # --- Audio Cue Paths ---
    AUDIO_CUE_START_RECORDING: Path = BASE_DIR / "assets/audio_cues/start_recording.mp3"

    # --- Audio Processing Settings ---
    # General Audio
    SAMPLE_WIDTH: int = 2  # Sample width in bytes (e.g., 2 for 16-bit audio)
    FFMPEG_PCM_FORMAT: str = (
        "s16le"  # FFmpeg format string for PCM data (signed 16-bit little-endian)
    )

    # Discord Audio Format (for audio received from and sent to Discord)
    DISCORD_AUDIO_FRAME_RATE: int = 48000  # Samples per second, per channel
    DISCORD_AUDIO_CHANNELS: int = 2  # Number of audio channels (e.g., 2 for stereo)

    # Audio chunk sizes for different processing stages, derived from formats.
    # 20 ms of 48 kHz stereo s16 PCM (one Discord frame): 3840 bytes.
    DISCORD_CHUNK_SIZE: int = bytes_for_ms(48000, 2, 20)
    # 80 ms of 16 kHz mono s16 PCM: 2560 bytes = 1280 samples, the window
    # openWakeWord advances its features by on each predict() call.
    WAKE_WORD_CHUNK_SIZE: int = bytes_for_ms(16000, 1, 80)
    # 40 ms of 48 kHz stereo s16 PCM fed to each streaming resample step.
    VAD_PROCESSING_CHUNK: int = bytes_for_ms(48000, 2, 40)

    # Longest single recording before it is ended and sent automatically.
    # Also unsticks wake-word recordings where VAD never detects speech.
    # Capped so a stuck push-to-talk cannot grow the buffer without bound.
    MAX_RECORDING_SECONDS_LIMIT: float = 600.0
    MAX_RECORDING_SECONDS: float = parse_positive_float_env(
        "MAX_RECORDING_SECONDS", "120", max_value=MAX_RECORDING_SECONDS_LIMIT
    )

    # Audio output backend: "ffmpeg" (legacy per-turn subprocess) or "pcm" (in-process ring buffer)
    AUDIO_OUTPUT_BACKEND: str = os.getenv("AUDIO_OUTPUT_BACKEND", "ffmpeg").lower()

    # Audio playback and processing constants
    AUDIO_PLAYBACK_QUEUE_SIZE: int = 1000  # Max audio chunks in playback queue
    # Most unplayed audio buffered per playback stream. Beyond this (or the
    # chunk limit) later chunks are dropped, keeping a contiguous prefix.
    AUDIO_PLAYBACK_MAX_BUFFERED_SECONDS: float = 300.0
    FFMPEG_PROCESS_CLEANUP_TIMEOUT: float = 2.0  # Seconds to wait for FFmpeg cleanup

    # --- Wake Word & VAD Settings ---
    # openWakeWord settings
    WAKE_WORD_MODEL_PATH: Path = _resolve_path(
        os.getenv("WAKE_WORD_MODEL_PATH"), BASE_DIR / "assets/wakeword_models/alexa_v0.1.onnx"
    )
    WAKE_WORD_THRESHOLD: float = 0.5  # Confidence threshold for detection
    # VAD inside openWakeWord to improve ww accuracy.
    WAKE_WORD_VAD_THRESHOLD: float = 0.5
    WAKE_WORD_SAMPLE_RATE: int = 16000  # Sample rate for wake word model (Hz)

    # webrtcvad settings for end-of-speech detection
    VAD_SAMPLE_RATE: int = 16000  # Sample rate for VAD processing (Hz)
    VAD_FRAME_DURATION_MS: int = 30  # Frame duration for VAD (10, 20, or 30)
    VAD_AGGRESSIVENESS: int = 1  # VAD aggressiveness (0-3), 1 is a good balance
    VAD_GRACE_PERIOD_MS: int = parse_positive_int_env(
        "VAD_GRACE_PERIOD_MS", "3000", max_value=30000
    )
    VAD_MIN_SPEECH_DURATION_MS: int = 250  # Min speech to trigger recording stop
    VAD_SILENCE_TIMEOUT_MS: int = parse_positive_int_env(
        "VAD_SILENCE_TIMEOUT_MS", "1000", max_value=30000
    )
    # End a wake-word recording that never contained speech after this long.
    VAD_NO_SPEECH_TIMEOUT_MS: int = parse_positive_int_env(
        "VAD_NO_SPEECH_TIMEOUT_MS", "8000", max_value=60000
    )

    # --- Live Conversation Window Settings ---
    SYSTEM_INSTRUCTION: str = os.getenv("SYSTEM_INSTRUCTION", _DEFAULT_SYSTEM_INSTRUCTION).strip()
    LIVE_READY_CUE: bool = os.getenv("LIVE_READY_CUE", "1") == "1"
    LIVE_START_TIMEOUT_S: float = parse_positive_float_env(
        "LIVE_START_TIMEOUT_S", "5", max_value=15.0
    )
    LIVE_MODEL: str = os.getenv("LIVE_MODEL", "gpt-live-1.2")
    LIVE_SPEECH_EAGERNESS: str = os.getenv("LIVE_SPEECH_EAGERNESS", "").strip().lower()
    LIVE_VOICE: str = os.getenv("LIVE_VOICE", "marin")
    LIVE_BACKEND_MODEL: str = os.getenv("LIVE_BACKEND_MODEL", "gpt-6-luna").strip()
    LIVE_BACKEND_REASONING_EFFORT: str = os.getenv(
        "LIVE_BACKEND_REASONING_EFFORT", "low"
    ).strip().lower()
    LIVE_ENABLE_WEB_SEARCH: bool = os.getenv("LIVE_ENABLE_WEB_SEARCH", "1") == "1"
    LIVE_WINDOW_IDLE_SECONDS: float = parse_positive_float_env(
        "LIVE_WINDOW_IDLE_SECONDS", "30", max_value=300.0
    )
    LIVE_WINDOW_MAX_SECONDS: float = parse_positive_float_env(
        "LIVE_WINDOW_MAX_SECONDS", "900", max_value=3600.0
    )
    LIVE_DELEGATION_MAX_WAIT_S: float = parse_positive_float_env(
        "LIVE_DELEGATION_MAX_WAIT_S", "120", max_value=600.0
    )
    LIVE_HANDOFF_IDLE_S: float = parse_positive_float_env(
        "LIVE_HANDOFF_IDLE_S", "8", max_value=120.0
    )
    LIVE_PREROLL_MAX_MS: int = parse_positive_int_env(
        "LIVE_PREROLL_MAX_MS", "4000", max_value=10000
    )
    LIVE_FORK_TIMEOUT_MS: int = parse_positive_int_env(
        "LIVE_FORK_TIMEOUT_MS", "1500", max_value=15000
    )
    LIVE_STORE_SESSIONS: bool = os.getenv("LIVE_STORE_SESSIONS", "0") == "1"
    LIVE_CONTEXT_SCOPE: str = os.getenv("LIVE_CONTEXT_SCOPE", "user").strip().lower()
    LIVE_CONTEXT_TTL_S: float = parse_positive_float_env(
        "LIVE_CONTEXT_TTL_S", "1800", max_value=86400.0
    )
    LIVE_BARGE_MIN_SPEECH_MS: int = parse_positive_int_env(
        "LIVE_BARGE_MIN_SPEECH_MS", "120", max_value=2000
    )
    LIVE_BARGE_FLUSH_MS: int = parse_positive_int_env(
        "LIVE_BARGE_FLUSH_MS", "200", max_value=5000
    )
    LIVE_BARGE_UNDUCK_MS: int = parse_positive_int_env(
        "LIVE_BARGE_UNDUCK_MS", "300", max_value=5000
    )

    # --- Turn provider settings (aliased by src/ai_services/providers/*/config.py) ---
    OPENAI_REALTIME_MODEL_NAME: str = os.getenv(
        "OPENAI_REALTIME_MODEL_NAME", "gpt-realtime-2.1-mini"
    )
    # Bounded wait for the initial socket handshake and session.updated validation.
    OPENAI_SESSION_SETUP_TIMEOUT: float = parse_positive_float_env(
        "OPENAI_SESSION_SETUP_TIMEOUT", "10.0"
    )
    # Bounded wait for individual outbound Realtime operations (append/commit/create/cancel).
    OPENAI_REQUEST_TIMEOUT: float = parse_positive_float_env(
        "OPENAI_REQUEST_TIMEOUT", "10.0"
    )
    GEMINI_REALTIME_MODEL_NAME: str = os.getenv(
        "GEMINI_REALTIME_MODEL_NAME", "gemini-live-1"
    )
    GEMINI_ENABLE_GOOGLE_SEARCH: bool = (
        os.getenv("GEMINI_ENABLE_GOOGLE_SEARCH", "1") == "1"
    )
    # Bounded timeouts for socket open and outbound send operations.
    GEMINI_SESSION_SETUP_TIMEOUT: float = parse_positive_float_env(
        "GEMINI_SESSION_SETUP_TIMEOUT", "10.0"
    )
    GEMINI_REQUEST_TIMEOUT: float = parse_positive_float_env(
        "GEMINI_REQUEST_TIMEOUT", "10.0"
    )

    # --- Gemini Live Duplex Window Settings ---
    GEMINI_LIVE_MODEL: str = os.getenv(
        "GEMINI_LIVE_MODEL", "gemini-live-duplex-1"
    ).strip()
    GEMINI_LIVE_VOICE: str = os.getenv("GEMINI_LIVE_VOICE", "Kore").strip()
    GEMINI_LIVE_ENABLE_GOOGLE_SEARCH: bool = (
        os.getenv("GEMINI_LIVE_ENABLE_GOOGLE_SEARCH", "1") == "1"
    )

    # Minimum turn duration for all turn providers.
    MIN_OPENAI_TURN_DURATION_MS: int = 100
    TURN_REPLY_WAIT_S: float = 30.0

    # Each openWakeWord detector holds several ONNX sessions; bound the total.
    MAX_WAKE_WORD_DETECTORS_PER_GUILD: int = parse_positive_int_env(
        "MAX_WAKE_WORD_DETECTORS_PER_GUILD", "10", max_value=1000
    )
    MAX_WAKE_WORD_DETECTORS_GLOBAL: int = parse_positive_int_env(
        "MAX_WAKE_WORD_DETECTORS_GLOBAL", "25", max_value=1000
    )

    # --- Logging Configuration ---
    LOG_FILE: str = os.getenv("LOG_FILE", str(BASE_DIR / "logs" / "discord_bot.log"))
    LOG_LEVEL: int | str = os.getenv("LOG_LEVEL", "INFO")
    LOG_CONSOLE_LEVEL: int | str = os.getenv("LOG_CONSOLE_LEVEL", "INFO")
    LOG_THIRD_PARTY_DEBUG: bool = os.getenv("LOG_THIRD_PARTY_DEBUG", "") == "1"
    # Opt-in logging of transcripts and other provider payload content.
    LOG_PROVIDER_CONTENT: bool = os.getenv("LOG_PROVIDER_CONTENT", "") == "1"
    LOG_MAX_SIZE: int = (
        5 * 1024 * 1024
    )  # Max size of a log file before rotation (in bytes)
    LOG_BACKUP_COUNT: int = 3  # Number of backup log files to keep

    # --- API Keys ---
    OPENAI_API_KEY: str | None = os.getenv("OPENAI_API_KEY")
    GEMINI_API_KEY: str | None = os.getenv("GEMINI_API_KEY")

    @classmethod
    def provider_key_env(cls, name: str) -> str | None:
        return cls.PROVIDER_KEY_ENV.get(name)

    @classmethod
    def usable_providers(cls) -> list[str]:
        return [
            name for name, key in cls.PROVIDER_KEY_ENV.items()
            if (getattr(cls, key) or "").strip()
        ]

    @classmethod
    def startup_warnings(cls) -> list[str]:
        warnings = []
        provider = cls.AI_SERVICE_PROVIDER
        usable = cls.usable_providers()
        if provider not in usable:
            warnings.append(
                f"AI_SERVICE_PROVIDER={provider} needs {cls.provider_key_env(provider)}, "
                f"which is not set. {cls.COMMAND_PREFIX}connect will fail. "
                f"Usable providers: {', '.join(usable) or 'none'}."
            )
        budget_ms = cls.LIVE_START_TIMEOUT_S * 1000
        timeout_settings = "LIVE_START_TIMEOUT_S"
        if cls.LIVE_STORE_SESSIONS:
            budget_ms += cls.LIVE_FORK_TIMEOUT_MS
            timeout_settings += " plus LIVE_FORK_TIMEOUT_MS"
        if cls.LIVE_PREROLL_MAX_MS < budget_ms:
            warnings.append(
                f"LIVE_PREROLL_MAX_MS={cls.LIVE_PREROLL_MAX_MS} is shorter than the "
                f"Live startup budget ({budget_ms:g} ms from {timeout_settings}). "
                "Slow starts may drop initial speech."
            )
        return warnings

    @classmethod
    def validate(cls) -> None:
        """Validate required configuration variables.

        This method checks that all critical configuration variables are set
        and have valid values. It is called automatically when the module
        is imported.

        Returns:
            None.

        Raises:
            ConfigurationError: If a required configuration is missing or invalid.
        """
        if not cls.DISCORD_TOKEN:
            raise ConfigurationError(
                "DISCORD_TOKEN environment variable not set or empty."
            )

        if cls.AUDIO_OUTPUT_BACKEND not in ("ffmpeg", "pcm"):
            raise ConfigurationError(
                f"AUDIO_OUTPUT_BACKEND must be 'ffmpeg' or 'pcm', got {cls.AUDIO_OUTPUT_BACKEND!r}."
            )
        if cls.LIVE_SPEECH_EAGERNESS not in {"", "low", "medium", "high"}:
            raise ConfigurationError("LIVE_SPEECH_EAGERNESS must be empty, low, medium or high.")
        if cls.LIVE_CONTEXT_SCOPE not in ("user", "channel"):
            raise ConfigurationError(
                f"LIVE_CONTEXT_SCOPE must be 'user' or 'channel', got {cls.LIVE_CONTEXT_SCOPE!r}."
            )

        # Validate that AI_SERVICE_PROVIDER has a recognized value
        if cls.AI_SERVICE_PROVIDER not in cls.SUPPORTED_AI_PROVIDERS:
            raise ConfigurationError(
                f"Unsupported AI_SERVICE_PROVIDER: '{cls.AI_SERVICE_PROVIDER}'. "
                f"Must be one of: {', '.join(sorted(cls.SUPPORTED_AI_PROVIDERS))}"
            )
        if cls.AI_SERVICE_PROVIDER == "openai-live":
            cls.validate_live_provider()
        elif cls.AI_SERVICE_PROVIDER == "gemini-live":
            cls.validate_gemini_live_provider()

        # Validate logging configuration
        if not isinstance(cls.LOG_MAX_SIZE, int):
            raise ConfigurationError(
                f"LOG_MAX_SIZE must be an int, but got {type(cls.LOG_MAX_SIZE).__name__}."
            )
        if not isinstance(cls.LOG_BACKUP_COUNT, int):
            raise ConfigurationError(
                f"LOG_BACKUP_COUNT must be an int, but got {type(cls.LOG_BACKUP_COUNT).__name__}."
            )

        parse_log_level("LOG_LEVEL", cls.LOG_LEVEL)
        parse_log_level("LOG_CONSOLE_LEVEL", cls.LOG_CONSOLE_LEVEL)

        # Validate VAD & Wake Word settings
        if cls.VAD_AGGRESSIVENESS not in (0, 1, 2, 3):
            raise ConfigurationError(
                "VAD_AGGRESSIVENESS must be an integer from 0 to 3."
            )
        if cls.VAD_FRAME_DURATION_MS not in (10, 20, 30):
            raise ConfigurationError("VAD_FRAME_DURATION_MS must be 10, 20, or 30.")
        if not (0.0 <= cls.WAKE_WORD_THRESHOLD <= 1.0):
            raise ConfigurationError("WAKE_WORD_THRESHOLD must be between 0.0 and 1.0.")
        if not (0.0 <= cls.WAKE_WORD_VAD_THRESHOLD <= 1.0):
            raise ConfigurationError(
                "WAKE_WORD_VAD_THRESHOLD must be between 0.0 and 1.0."
            )
        for name in (
            "VAD_NO_SPEECH_TIMEOUT_MS",
            "MIN_OPENAI_TURN_DURATION_MS",
            "MAX_WAKE_WORD_DETECTORS_PER_GUILD",
            "MAX_WAKE_WORD_DETECTORS_GLOBAL",
        ):
            if not _is_positive_int(getattr(cls, name)):
                raise ConfigurationError(f"{name} must be a positive integer.")
        if cls.MAX_WAKE_WORD_DETECTORS_PER_GUILD > cls.MAX_WAKE_WORD_DETECTORS_GLOBAL:
            raise ConfigurationError(
                "MAX_WAKE_WORD_DETECTORS_PER_GUILD must not exceed "
                "MAX_WAKE_WORD_DETECTORS_GLOBAL."
            )

    @classmethod
    def validate_live_provider(cls) -> None:
        """Validate OpenAI Live settings lazily when openai-live is selected."""
        if not cls.OPENAI_API_KEY:
            raise ConfigurationError(
                "OPENAI_API_KEY is required for openai-live. See .env.example."
            )
        if cls.LIVE_ENABLE_WEB_SEARCH and not cls.LIVE_BACKEND_MODEL:
            raise ConfigurationError(
                "LIVE_BACKEND_MODEL is required when LIVE_ENABLE_WEB_SEARCH=1. "
                "Set LIVE_BACKEND_MODEL (e.g. gpt-6-luna) or set LIVE_ENABLE_WEB_SEARCH=0. "
                "See .env.example."
            )


    @classmethod
    def validate_gemini_live_provider(cls) -> None:
        """Validate Gemini Live Duplex settings lazily when gemini-live is selected."""
        if not cls.GEMINI_API_KEY:
            raise ConfigurationError(
                "GEMINI_API_KEY is required for gemini-live. See .env.example."
            )
        if not cls.GEMINI_LIVE_MODEL:
            raise ConfigurationError(
                "GEMINI_LIVE_MODEL must not be empty. See .env.example."
            )


Config.validate()  # Validate configuration on import
