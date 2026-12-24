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
import re
import shutil
from collections.abc import Callable
from pathlib import Path

from dotenv import load_dotenv

from src.exceptions import ConfigurationError

_PRE_DOTENV_ENV = dict(os.environ)
load_dotenv()

DELEGATION_MODES = ("cloud", "local")
_DEFAULT_WORKDIR = "~/.voicecordai/pi-work"
_DEFAULT_ALLOWLIST = "PATH,HOME,USER,LOGNAME,SHELL,LANG,LC_ALL,LC_CTYPE,TERM,TMPDIR,XDG_CONFIG_HOME,XDG_DATA_HOME,XDG_CACHE_HOME"
_CREDENTIALS = {"DISCORD_TOKEN", "OPENAI_API_KEY", "GEMINI_API_KEY"}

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


def parse_bool_env(name: str, default: bool) -> bool:
    """Use the default for unset or blank values and reject unknown spellings."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    norm = raw.strip().lower()
    if norm in {"1", "true", "yes", "on"}:
        return True
    if norm in {"0", "false", "no", "off"}:
        return False
    raise ConfigurationError(
        f"{name} must be a boolean (1/0, true/false, yes/no, on/off)."
    )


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


def parse_int_range_env(name: str, default: int, *, lo: int, hi: int) -> int:
    raw = os.getenv(name, str(default)).strip()
    if re.fullmatch(r"[0-9]{1,10}", raw) and lo <= int(raw) <= hi:
        return int(raw)
    raise ConfigurationError(f"{name} must be an integer between {lo} and {hi}.")


def _card_channel() -> int | None:
    value = os.getenv("TASK_CARD_CHANNEL", "").strip()
    if not value:
        return None
    if not re.fullmatch("[0-9]{1,20}", value) or not 0 < int(value) < 2**64:
        raise ConfigurationError("TASK_CARD_CHANNEL must be a positive Discord ID.")
    return int(value)


_pi_errors: list[str] = []


def _local_setting[T](read: Callable[[], T], default: T) -> T:
    """Snapshot once but defer errors until local execution is selected."""
    try:
        return read()
    except ConfigurationError as error:
        _pi_errors.append(error.args[0])
        return default


def _agent_dir() -> Path | None:
    raw = os.getenv("PI_AGENT_DIR", "").strip()
    return Path(raw) if raw else None


def _workdir() -> Path:
    try:
        path = Path(os.getenv("PI_WORKDIR", _DEFAULT_WORKDIR)).expanduser()
    except (RuntimeError, ValueError, KeyError):
        raise ConfigurationError("PI_WORKDIR must be an absolute path.") from None
    if not path.is_absolute():
        raise ConfigurationError("PI_WORKDIR must be an absolute path.")
    return path


def parse_id_set_env(name: str) -> frozenset[int]:
    """Parse comma-separated positive Discord IDs. Unset or blank means empty.

    Whitespace around each ID is ignored. Empty items (``"1,,2"`` or a trailing
    comma) are rejected so a typo cannot silently drop an ID from an allow-list.
    """
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return frozenset()
    ids: set[int] = set()
    for item in raw.split(","):
        token = item.strip()
        if not (token.isascii() and token.isdigit()) or int(token) <= 0:
            raise ConfigurationError(
                f"{name} must be a comma-separated list of positive integer "
                f"Discord IDs; invalid entry {token!r}."
            )
        ids.add(int(token))
    return frozenset(ids)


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

    BASE_DIR: Path = _BASE_DIR

    # --- Core Bot Settings ---
    DISCORD_TOKEN: str | None = os.getenv("DISCORD_TOKEN")
    COMMAND_PREFIX: str = os.getenv("COMMAND_PREFIX", "/")  # Prefix for bot commands
    AI_SERVICE_PROVIDER: str = os.getenv("AI_SERVICE_PROVIDER", "openai-live").lower()
    CHECK_LATEST_MODELS: bool = parse_bool_env("CHECK_LATEST_MODELS", True)

    DELEGATION_MODE = os.getenv("DELEGATION_MODE", "cloud").strip().lower()
    PI_COMMAND = os.getenv("PI_COMMAND", "pi")
    PI_MODEL = os.getenv("PI_MODEL", "")
    PI_WORKDIR = _local_setting(_workdir, Path())
    PI_AGENT_DIR = _agent_dir()
    PI_CLEAN_CONTEXT = _local_setting(
        lambda: parse_bool_env("PI_CLEAN_CONTEXT", False), False
    )
    PI_ENV_ALLOWLIST = frozenset(
        key.strip()
        for key in os.getenv("PI_ENV_ALLOWLIST", _DEFAULT_ALLOWLIST).split(",")
    )
    PI_MAX_JOBS_PER_GUILD = _local_setting(
        lambda: parse_int_range_env("PI_MAX_JOBS_PER_GUILD", 1, lo=1, hi=4), 1
    )
    PI_JOB_TIMEOUT_S = _local_setting(
        lambda: parse_positive_float_env("PI_JOB_TIMEOUT_S", "300", max_value=1800),
        300.0,
    )
    TASK_CARD_CHANNEL = _card_channel()

    # --- Voice & Connection Settings ---
    AI_SERVICE_CONNECTION_TIMEOUT: float = 30.0  # Timeout for AI service connections
    # Leave the voice channel after it has had no human members for this long.
    EMPTY_CHANNEL_TIMEOUT_SECONDS: float = parse_positive_float_env(
        "EMPTY_CHANNEL_TIMEOUT_SECONDS", "300"
    )

    # --- UI/UX Settings ---
    REACTION_GRANT_CONSENT: str = os.getenv("REACTION_GRANT_CONSENT", "👂")
    REACTION_TRIGGER_PTT: str = os.getenv("REACTION_TRIGGER_PTT", "🎙️")

    # --- Access Control ---
    # Comma-separated Discord role and user IDs allowed to run commands and to
    # interact by voice. Both empty (the default) leaves the bot open to everyone.
    ALLOWED_ROLE_IDS: frozenset[int] = parse_id_set_env("ALLOWED_ROLE_IDS")
    ALLOWED_USER_IDS: frozenset[int] = parse_id_set_env("ALLOWED_USER_IDS")

    # --- Audio Cue Paths ---
    AUDIO_CUE_START_RECORDING: Path = BASE_DIR / "assets/audio_cues/start_recording.mp3"
    AUDIO_CUE_LIVE_START: Path = BASE_DIR / "assets/audio_cues/live_start.wav"
    AUDIO_CUE_LIVE_END: Path = BASE_DIR / "assets/audio_cues/live_end.wav"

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
        os.getenv("WAKE_WORD_MODEL_PATH"),
        BASE_DIR / "assets/wakeword_models/alexa_v0.1.onnx",
    )
    WAKE_WORD_THRESHOLD: float = 0.5  # Confidence threshold for detection
    # VAD inside openWakeWord to improve ww accuracy.
    WAKE_WORD_VAD_THRESHOLD: float = 0.5
    WAKE_WORD_SAMPLE_RATE: int = 16000  # Sample rate for wake word model (Hz)

    # webrtcvad settings for end-of-speech detection
    VAD_SAMPLE_RATE: int = 16000  # Sample rate for VAD processing (Hz)
    VAD_FRAME_DURATION_MS: int = 30  # Frame duration for VAD (10, 20, or 30)
    VAD_AGGRESSIVENESS: int = parse_int_range_env("VAD_AGGRESSIVENESS", 1, lo=0, hi=3)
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
    SYSTEM_INSTRUCTION: str = os.getenv(
        "SYSTEM_INSTRUCTION", _DEFAULT_SYSTEM_INSTRUCTION
    ).strip()
    LIVE_READY_CUE: bool = parse_bool_env("LIVE_READY_CUE", True)
    LIVE_START_TIMEOUT_S: float = parse_positive_float_env(
        "LIVE_START_TIMEOUT_S", "5", max_value=15.0
    )
    LIVE_MODEL: str = os.getenv("LIVE_MODEL", "gpt-live-1.2")
    LIVE_SPEECH_EAGERNESS: str = os.getenv("LIVE_SPEECH_EAGERNESS", "").strip().lower()
    LIVE_VOICE: str = os.getenv("LIVE_VOICE", "marin")
    LIVE_BACKEND_MODEL: str = os.getenv("LIVE_BACKEND_MODEL", "gpt-6-luna").strip()
    LIVE_BACKEND_REASONING_EFFORT: str = (
        os.getenv("LIVE_BACKEND_REASONING_EFFORT", "low").strip().lower()
    )
    LIVE_ENABLE_WEB_SEARCH: bool = parse_bool_env("LIVE_ENABLE_WEB_SEARCH", True)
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
        "LIVE_PREROLL_MAX_MS", "5000", max_value=10000
    )
    LIVE_FORK_TIMEOUT_MS: int = parse_positive_int_env(
        "LIVE_FORK_TIMEOUT_MS", "1500", max_value=15000
    )
    LIVE_STORE_SESSIONS: bool = parse_bool_env("LIVE_STORE_SESSIONS", False)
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

    # --- Turn provider settings (read by the *Settings.from_config() builders) ---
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
    GEMINI_ENABLE_GOOGLE_SEARCH: bool = parse_bool_env(
        "GEMINI_ENABLE_GOOGLE_SEARCH", True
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
    GEMINI_LIVE_ENABLE_GOOGLE_SEARCH: bool = parse_bool_env(
        "GEMINI_LIVE_ENABLE_GOOGLE_SEARCH", True
    )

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
    LOG_THIRD_PARTY_DEBUG: bool = parse_bool_env("LOG_THIRD_PARTY_DEBUG", False)
    # Opt-in logging of transcripts and other provider payload content.
    LOG_PROVIDER_CONTENT: bool = parse_bool_env("LOG_PROVIDER_CONTENT", False)
    LOG_MAX_SIZE: int = (
        5 * 1024 * 1024
    )  # Max size of a log file before rotation (in bytes)
    LOG_BACKUP_COUNT: int = 3  # Number of backup log files to keep

    # --- API Keys ---
    OPENAI_API_KEY: str | None = os.getenv("OPENAI_API_KEY")
    GEMINI_API_KEY: str | None = os.getenv("GEMINI_API_KEY")

    @classmethod
    def validate_local_tasks(cls) -> None:
        if not cls.ALLOWED_USER_IDS:
            raise ConfigurationError("Local tasks require explicit ALLOWED_USER_IDS.")
        cls._validate_pi()

    @classmethod
    def _validate_pi(cls) -> None:
        if _pi_errors:
            raise ConfigurationError(_pi_errors[0])
        if cls.PI_AGENT_DIR is not None and not cls.PI_AGENT_DIR.is_absolute():
            raise ConfigurationError("PI_AGENT_DIR must be an absolute path.")
        if cls.PI_COMMAND in {".", ".."} or not re.fullmatch(
            r"(?:[A-Za-z0-9_.+-]+|/[A-Za-z0-9_./+ -]+)", cls.PI_COMMAND
        ):
            raise ConfigurationError(
                "PI_COMMAND must be an executable name or absolute path."
            )
        if cls.PI_MODEL and (
            len(cls.PI_MODEL) > 200
            or not re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._:/+-]*",
                cls.PI_MODEL,
            )
        ):
            raise ConfigurationError(
                "PI_MODEL must be a provider/model identifier (max 200 characters)."
            )
        if cls.PI_ENV_ALLOWLIST & _CREDENTIALS or not all(
            re.fullmatch("[A-Z_][A-Z0-9_]*", key) for key in cls.PI_ENV_ALLOWLIST
        ):
            raise ConfigurationError(
                "PI_ENV_ALLOWLIST must contain only uppercase variable names, never bot credentials."
            )

    @classmethod
    def pi_child_env(cls) -> dict[str, str]:
        cls._validate_pi()
        secrets = {
            value
            for value in (cls.DISCORD_TOKEN, cls.OPENAI_API_KEY, cls.GEMINI_API_KEY)
            if value
        }
        env = {
            k: v
            for k, v in _PRE_DOTENV_ENV.items()
            if k in cls.PI_ENV_ALLOWLIST
            and v not in secrets
            and not any(len(secret) >= 8 and secret in v for secret in secrets)
        }
        if not env.get("PATH") or not env.get("HOME"):
            raise ConfigurationError(
                "PI_ENV_ALLOWLIST and parent environment must provide PATH and HOME."
            )
        return env

    @classmethod
    def resolve_pi_agent_dir(cls) -> Path | None:
        path = cls.PI_AGENT_DIR
        if path is None:
            return None
        try:
            resolved = path.resolve(strict=True)
            base = cls.BASE_DIR.resolve()
            info = resolved.stat()
            if (
                path.is_absolute()
                and not path.is_symlink()
                and resolved.is_dir()
                and info.st_uid == os.getuid()
                and not info.st_mode & 0o077
                and os.access(resolved, os.R_OK | os.W_OK | os.X_OK)
                and not resolved.is_relative_to(base)
                and not base.is_relative_to(resolved)
                and not os.path.lexists(resolved / ".env")
            ):
                return resolved
        except (OSError, ValueError, RuntimeError):
            pass
        raise ConfigurationError(
            "PI_AGENT_DIR must be an existing owned private directory outside the repo without .env."
        )

    @classmethod
    def resolve_pi_launch(cls) -> tuple[Path, Path]:
        """Filesystem preflight. Run off-loop and only when selecting local mode."""
        env = cls.pi_child_env()
        exe = shutil.which(cls.PI_COMMAND, path=env["PATH"])
        if os.name != "posix" or not exe or not Path(exe).is_absolute():
            raise ConfigurationError(
                "PI_COMMAND must identify an executable on a POSIX host."
            )
        try:
            work = cls.PI_WORKDIR.resolve()
            base = cls.BASE_DIR.resolve()
            if (
                cls.PI_WORKDIR.is_absolute()
                and not work.is_relative_to(base)
                and not base.is_relative_to(work)
            ):
                if cls.PI_WORKDIR == Path(_DEFAULT_WORKDIR).expanduser():
                    work.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
                    work.mkdir(mode=0o700, exist_ok=True)
                info = work.stat()
                if (
                    work.is_dir()
                    and info.st_uid == os.getuid()
                    and not info.st_mode & 0o022
                    and os.access(work, os.R_OK | os.W_OK | os.X_OK)
                    and not os.path.lexists(work / ".env")
                ):
                    return Path(exe), work
        except (OSError, ValueError, RuntimeError):
            pass
        raise ConfigurationError(
            "PI_WORKDIR must be an owned, accessible private directory outside the repo without .env."
        )

    @classmethod
    def startup_warnings(cls) -> list[str]:
        """Provider-independent warnings; provider key warnings live in the registry."""
        warnings = []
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
        if cls.DELEGATION_MODE not in DELEGATION_MODES:
            raise ConfigurationError("DELEGATION_MODE must be cloud or local.")
        if cls.DELEGATION_MODE == "local":
            cls.validate_local_tasks()
        if not cls.DISCORD_TOKEN:
            raise ConfigurationError(
                "DISCORD_TOKEN environment variable not set or empty."
            )

        if not cls.COMMAND_PREFIX.strip():
            raise ConfigurationError("COMMAND_PREFIX must not be blank.")
        if cls.REACTION_GRANT_CONSENT.replace(
            "\ufe0f", ""
        ) == cls.REACTION_TRIGGER_PTT.replace("\ufe0f", ""):
            raise ConfigurationError(
                "REACTION_GRANT_CONSENT and REACTION_TRIGGER_PTT must be distinct."
            )

        if cls.AUDIO_OUTPUT_BACKEND not in ("ffmpeg", "pcm"):
            raise ConfigurationError(
                f"AUDIO_OUTPUT_BACKEND must be 'ffmpeg' or 'pcm', got {cls.AUDIO_OUTPUT_BACKEND!r}."
            )
        if cls.LIVE_SPEECH_EAGERNESS not in {"", "low", "medium", "high"}:
            raise ConfigurationError(
                "LIVE_SPEECH_EAGERNESS must be empty, low, medium or high."
            )
        if cls.LIVE_CONTEXT_SCOPE not in ("user", "channel"):
            raise ConfigurationError(
                f"LIVE_CONTEXT_SCOPE must be 'user' or 'channel', got {cls.LIVE_CONTEXT_SCOPE!r}."
            )

        # AI_SERVICE_PROVIDER is validated by src.ai_services.registry
        # (validate_selected_provider), which main.py runs at import time.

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


Config.validate()  # Validate configuration on import
