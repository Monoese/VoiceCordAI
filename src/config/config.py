"""
Application configuration module.

This module defines the Config class, which centralizes all
application-wide settings, such as API keys, server URLs,
audio processing parameters, and logging configurations.
It loads values from environment variables and provides
validation for required settings.
"""

import logging
import os
from pathlib import Path
from typing import Optional, Union

from dotenv import load_dotenv

from src.exceptions import ConfigurationError

load_dotenv()


class Config:
    """
    Centralized configuration settings for the application.

    This class holds all static configuration parameters, loaded primarily
    from environment variables. It includes settings for API keys,
    server connections, audio processing, bot behavior, and logging.
    The `validate` method ensures that critical configurations are present.
    """

    # Supported AI service providers
    SUPPORTED_AI_PROVIDERS: frozenset[str] = frozenset({"openai", "gemini"})

    BASE_DIR: Path = (
        Path(__file__).resolve().parent.parent.parent
    )  # Base directory of the project

    # --- Core Bot Settings ---
    DISCORD_TOKEN: Optional[str] = os.getenv("DISCORD_TOKEN")
    COMMAND_PREFIX: str = os.getenv("COMMAND_PREFIX", "/")  # Prefix for bot commands
    # Determines which AI service manager to use ("openai" or "gemini")
    AI_SERVICE_PROVIDER: str = os.getenv("AI_SERVICE_PROVIDER", "openai").lower()

    # --- Voice & Connection Settings ---
    CONNECTION_TIMEOUT: int = (
        15 * 60
    )  # Timeout for voice channel connections in seconds
    CONNECTION_CHECK_INTERVAL: float = float(
        os.getenv("CONNECTION_CHECK_INTERVAL", "10.0")
    )
    AI_SERVICE_CONNECTION_TIMEOUT: float = 30.0  # Timeout for AI service connections
    # Leave the voice channel after it has had no human members for this long.
    EMPTY_CHANNEL_TIMEOUT_SECONDS: float = float(
        os.getenv("EMPTY_CHANNEL_TIMEOUT_SECONDS", "300")
    )
    CHUNK_DURATION_MS: int = 500  # Duration of audio chunks in milliseconds

    # --- UI/UX Settings ---
    REACTION_GRANT_CONSENT: str = os.getenv("REACTION_GRANT_CONSENT", "👂")
    REACTION_TRIGGER_PTT: str = os.getenv("REACTION_TRIGGER_PTT", "🎙️")

    # --- Audio Cue Paths ---
    AUDIO_CUE_START_RECORDING: Path = BASE_DIR / "assets/audio_cues/start_recording.mp3"
    AUDIO_CUE_END_RECORDING: Path = BASE_DIR / "assets/audio_cues/end_recording.mp3"

    # --- Audio Processing Settings ---
    # General Audio
    SAMPLE_WIDTH: int = 2  # Sample width in bytes (e.g., 2 for 16-bit audio)
    FFMPEG_PCM_FORMAT: str = (
        "s16le"  # FFmpeg format string for PCM data (signed 16-bit little-endian)
    )

    # Discord Audio Format (for audio received from and sent to Discord)
    DISCORD_AUDIO_FRAME_RATE: int = 48000  # Samples per second, per channel
    DISCORD_AUDIO_CHANNELS: int = 2  # Number of audio channels (e.g., 2 for stereo)

    # Audio chunk sizes for different processing stages
    DISCORD_CHUNK_SIZE: int = 3840  # 20ms of 48kHz stereo (48000 * 2 * 2 / 50)
    WAKE_WORD_CHUNK_SIZE: int = 1280  # 80ms of 16kHz mono (16000 * 2 / 25)
    VAD_PROCESSING_CHUNK: int = 7680  # Minimum chunk size for resample operations

    # Longest single recording before it is ended and sent automatically.
    # Also unsticks wake-word recordings where VAD never detects speech.
    MAX_RECORDING_SECONDS: float = float(os.getenv("MAX_RECORDING_SECONDS", "120"))

    # Audio playback and processing constants
    AUDIO_PLAYBACK_QUEUE_SIZE: int = 1000  # Max audio chunks in playback queue
    AUDIO_LOG_SAMPLING_RATE: int = 100  # Log ~1% of frames (1 in 100)
    FFMPEG_PROCESS_CLEANUP_TIMEOUT: float = 2.0  # Seconds to wait for FFmpeg cleanup

    # --- Wake Word & VAD Settings ---
    # openWakeWord settings
    WAKE_WORD_MODEL_PATH: Path = BASE_DIR / "assets/wakeword_models/alexa_v0.1.onnx"
    WAKE_WORD_THRESHOLD: float = 0.5  # Confidence threshold for detection
    # VAD inside openWakeWord to improve ww accuracy.
    WAKE_WORD_VAD_THRESHOLD: float = 0.5
    WAKE_WORD_SAMPLE_RATE: int = 16000  # Sample rate for wake word model (Hz)

    # webrtcvad settings for end-of-speech detection
    VAD_SAMPLE_RATE: int = 16000  # Sample rate for VAD processing (Hz)
    VAD_FRAME_DURATION_MS: int = 30  # Frame duration for VAD (10, 20, or 30)
    VAD_AGGRESSIVENESS: int = 1  # VAD aggressiveness (0-3), 1 is a good balance
    VAD_GRACE_PERIOD_MS: int = (
        3000  # VAD will be ignored for this long after recording starts
    )
    VAD_MIN_SPEECH_DURATION_MS: int = 250  # Min speech to trigger recording stop
    VAD_SILENCE_TIMEOUT_MS: int = 1000  # Silence after speech to stop recording

    # --- Logging Configuration ---
    LOG_LEVEL: Union[int, str] = os.getenv(
        "LOG_LEVEL", "INFO"
    )  # General log level for file logs
    LOG_CONSOLE_LEVEL: Union[int, str] = os.getenv(
        "LOG_CONSOLE_LEVEL", "INFO"
    )  # Log level for console output
    LOG_MAX_SIZE: int = (
        5 * 1024 * 1024
    )  # Max size of a log file before rotation (in bytes)
    LOG_BACKUP_COUNT: int = 3  # Number of backup log files to keep

    # --- API Keys ---
    OPENAI_API_KEY: Optional[str] = os.getenv("OPENAI_API_KEY")
    GEMINI_API_KEY: Optional[str] = os.getenv("GEMINI_API_KEY")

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

        # Validate that AI_SERVICE_PROVIDER has a recognized value
        if cls.AI_SERVICE_PROVIDER not in cls.SUPPORTED_AI_PROVIDERS:
            raise ConfigurationError(
                f"Unsupported AI_SERVICE_PROVIDER: '{cls.AI_SERVICE_PROVIDER}'. "
                f"Must be one of: {', '.join(sorted(cls.SUPPORTED_AI_PROVIDERS))}"
            )

        # Validate logging configuration
        if not isinstance(cls.LOG_MAX_SIZE, int):
            raise ConfigurationError(
                f"LOG_MAX_SIZE must be an int, but got {type(cls.LOG_MAX_SIZE).__name__}."
            )
        if not isinstance(cls.LOG_BACKUP_COUNT, int):
            raise ConfigurationError(
                f"LOG_BACKUP_COUNT must be an int, but got {type(cls.LOG_BACKUP_COUNT).__name__}."
            )

        if isinstance(cls.LOG_LEVEL, str):
            # Check if the string is a valid log level name
            if not isinstance(logging.getLevelName(cls.LOG_LEVEL.upper()), int):
                raise ConfigurationError(
                    f"Invalid log level string from Config: '{cls.LOG_LEVEL}'"
                )
        elif not isinstance(cls.LOG_LEVEL, int):
            raise ConfigurationError(
                f"LOG_LEVEL must be a str or int, but got {type(cls.LOG_LEVEL).__name__}."
            )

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


Config.validate()  # Validate configuration on import
