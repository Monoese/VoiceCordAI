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

_REMOVED = (
    "REACTION_TRIGGER_PTT",
    "OPENAI_REALTIME_MODEL_NAME",
    "OPENAI_REQUEST_TIMEOUT",
    "GEMINI_REALTIME_MODEL_NAME",
    "GEMINI_ENABLE_GOOGLE_SEARCH",
    "AUDIO_OUTPUT_BACKEND",
    "CHECK_LATEST_MODELS",
    "GEMINI_REQUEST_TIMEOUT",
    "GEMINI_SESSION_SETUP_TIMEOUT",
    "LIVE_CONTEXT_SCOPE",
    "LIVE_CONTEXT_TTL_S",
    "LIVE_FORK_TIMEOUT_MS",
    "LIVE_HANDOFF_IDLE_S",
    "LIVE_STORE_SESSIONS",
    "LIVE_WINDOW_MAX_SECONDS",
    "MAX_RECORDING_SECONDS",
    "MAX_WAKE_WORD_DETECTORS_GLOBAL",
    "MAX_WAKE_WORD_DETECTORS_PER_GUILD",
    "OPENAI_SESSION_SETUP_TIMEOUT",
    "VAD_GRACE_PERIOD_MS",
    "VAD_NO_SPEECH_TIMEOUT_MS",
    "VAD_SILENCE_TIMEOUT_MS",
)

_BASE_DIR = Path(__file__).resolve().parents[2]
_DEFAULT_SYSTEM_INSTRUCTION = (
    "You are a friendly voice assistant in a Discord voice channel. "
    "Answer conversationally in the language of the person asking. "
    "Keep spoken answers to one to three sentences unless asked for more, "
    "with no markdown or lists. "
    "Before you search the web or use a tool, briefly say you're checking."
)


def _name_env(name: str, default: str) -> str:
    """A blank model, voice or reaction selects the default."""
    return os.getenv(name, "").strip() or default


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


def _workdir(name: str = "PI_WORKDIR", default: str = _DEFAULT_WORKDIR) -> Path:
    try:
        path = Path(os.getenv(name, default)).expanduser()
    except (RuntimeError, ValueError, KeyError):
        raise ConfigurationError(f"{name} must be an absolute path.") from None
    if not path.is_absolute():
        raise ConfigurationError(f"{name} must be an absolute path.")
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

    DELEGATION_MODE = os.getenv("DELEGATION_MODE", "cloud").strip().lower()
    TASK_APPROVAL = os.getenv("TASK_APPROVAL", "off").strip().lower()
    PI_COMMAND = os.getenv("PI_COMMAND", "pi")
    PI_MODEL = _name_env("PI_MODEL", "")
    PI_WORKDIR = _local_setting(_workdir, Path())
    DATA_DIR = _local_setting(lambda: _workdir("DATA_DIR", "~/.voicecordai"), Path())
    PI_AGENT_DIR = _agent_dir()
    PI_CLEAN_CONTEXT = _local_setting(
        lambda: parse_bool_env("PI_CLEAN_CONTEXT", False), False
    )
    PI_ENV_ALLOWLIST = frozenset(
        key.strip()
        for key in os.getenv("PI_ENV_ALLOWLIST", _DEFAULT_ALLOWLIST).split(",")
    )
    PI_MAX_JOBS_PER_GUILD = _local_setting(
        lambda: parse_int_range_env("PI_MAX_JOBS_PER_GUILD", 3, lo=1, hi=4), 3
    )
    PI_JOB_TIMEOUT_S = _local_setting(
        lambda: parse_positive_float_env("PI_JOB_TIMEOUT_S", "1800", max_value=1800),
        1800.0,
    )
    TASK_CARD_CHANNEL = _card_channel()

    # --- Voice & Connection Settings ---
    # Leave the voice channel after it has had no human members for this long.
    EMPTY_CHANNEL_TIMEOUT_SECONDS: float = parse_positive_float_env(
        "EMPTY_CHANNEL_TIMEOUT_SECONDS", "300"
    )

    # --- UI/UX Settings ---
    REACTION_GRANT_CONSENT: str = _name_env("REACTION_GRANT_CONSENT", "👂")

    # --- Access Control ---
    # Comma-separated Discord role and user IDs allowed to run commands and to
    # interact by voice. Both empty (the default) leaves the bot open to everyone.
    ALLOWED_ROLE_IDS: frozenset[int] = parse_id_set_env("ALLOWED_ROLE_IDS")
    ALLOWED_USER_IDS: frozenset[int] = parse_id_set_env("ALLOWED_USER_IDS")

    # --- Audio Cue Paths ---
    AUDIO_CUE_LIVE_START: Path = BASE_DIR / "assets/audio_cues/live_start.wav"
    AUDIO_CUE_LIVE_FAIL: Path = BASE_DIR / "assets/audio_cues/live_fail.wav"
    AUDIO_CUE_LIVE_END: Path = BASE_DIR / "assets/audio_cues/live_end.wav"

    # --- Audio Processing Settings ---
    # General Audio
    SAMPLE_WIDTH: int = 2  # Sample width in bytes (e.g., 2 for 16-bit audio)

    # Discord Audio Format (for audio received from and sent to Discord)
    DISCORD_AUDIO_FRAME_RATE: int = 48000  # Samples per second, per channel
    DISCORD_AUDIO_CHANNELS: int = 2  # Number of audio channels (e.g., 2 for stereo)

    # Audio chunk sizes for different processing stages, derived from formats.
    # 20 ms of 48 kHz stereo s16 PCM (one Discord frame): 3840 bytes.
    DISCORD_CHUNK_SIZE: int = bytes_for_ms(48000, 2, 20)
    # 80 ms of 16 kHz mono s16 PCM: 2560 bytes = 1280 samples, the window
    # openWakeWord scores at a time.
    WAKE_WORD_CHUNK_SIZE: int = bytes_for_ms(16000, 1, 80)

    # --- Wake Word & VAD Settings ---
    # openWakeWord settings
    WAKE_WORD_MODEL_PATH: Path = _resolve_path(
        os.getenv("WAKE_WORD_MODEL_PATH"),
        BASE_DIR / "assets/wakeword_models/alexa_v0.1.onnx",
    )
    WAKE_WORD_THRESHOLD: float = 0.5  # Confidence threshold for detection
    # A wake word counts only if Silero VAD also heard a voice.
    WAKE_WORD_VAD_THRESHOLD: float = 0.5
    WAKE_WORD_SAMPLE_RATE: int = 16000  # Sample rate for wake word model (Hz)

    # webrtcvad settings for detecting the speaker
    VAD_SAMPLE_RATE: int = 16000  # Sample rate for VAD processing (Hz)
    VAD_AGGRESSIVENESS: int = parse_int_range_env("VAD_AGGRESSIVENESS", 1, lo=0, hi=3)

    # --- Live Conversation Window Settings ---
    SYSTEM_INSTRUCTION: str = os.getenv(
        "SYSTEM_INSTRUCTION", _DEFAULT_SYSTEM_INSTRUCTION
    ).strip()
    LIVE_READY_CUE: bool = parse_bool_env("LIVE_READY_CUE", True)
    LIVE_START_TIMEOUT_S: float = parse_positive_float_env(
        "LIVE_START_TIMEOUT_S", "5", max_value=15.0
    )
    LIVE_MODEL: str = _name_env("LIVE_MODEL", "gpt-live-1.2")
    LIVE_SPEECH_EAGERNESS: str = os.getenv("LIVE_SPEECH_EAGERNESS", "").strip().lower()
    LIVE_VOICE: str = _name_env("LIVE_VOICE", "marin")
    LIVE_BACKEND_MODEL: str = _name_env("LIVE_BACKEND_MODEL", "gpt-6-luna")
    LIVE_BACKEND_REASONING_EFFORT: str = (
        os.getenv("LIVE_BACKEND_REASONING_EFFORT", "low").strip().lower()
    )
    LIVE_ENABLE_WEB_SEARCH: bool = parse_bool_env("LIVE_ENABLE_WEB_SEARCH", True)
    LIVE_WINDOW_IDLE_SECONDS: float = parse_positive_float_env(
        "LIVE_WINDOW_IDLE_SECONDS", "30", max_value=300.0
    )
    LIVE_BUTTON_IDLE_SECONDS: float = parse_positive_float_env(
        "LIVE_BUTTON_IDLE_SECONDS", "900", max_value=7200.0
    )
    LIVE_NO_REPLY_SECONDS: float = parse_positive_float_env(
        "LIVE_NO_REPLY_SECONDS", "60", max_value=300.0
    )
    LIVE_BUTTON_NO_REPLY_SECONDS: float = parse_positive_float_env(
        "LIVE_BUTTON_NO_REPLY_SECONDS", "1800", max_value=7200.0
    )
    LIVE_DELEGATION_MAX_WAIT_S: float = parse_positive_float_env(
        "LIVE_DELEGATION_MAX_WAIT_S", "120", max_value=600.0
    )
    LIVE_PREROLL_MAX_MS: int = parse_positive_int_env(
        "LIVE_PREROLL_MAX_MS", "10000", max_value=10000
    )

    # --- Gemini Live Duplex Window Settings ---
    GEMINI_LIVE_MODEL: str = _name_env("GEMINI_LIVE_MODEL", "gemini-live-duplex-1")
    GEMINI_LIVE_VOICE: str = _name_env("GEMINI_LIVE_VOICE", "Kore")
    GEMINI_LIVE_ENABLE_GOOGLE_SEARCH: bool = parse_bool_env(
        "GEMINI_LIVE_ENABLE_GOOGLE_SEARCH", False
    )

    # --- Logging Configuration ---
    LOG_FILE: str = os.getenv("LOG_FILE", str(BASE_DIR / "logs" / "discord_bot.log"))
    LOG_LEVEL: int | str = os.getenv("LOG_LEVEL", "INFO")
    LOG_CONSOLE_LEVEL: int | str = os.getenv("LOG_CONSOLE_LEVEL", "INFO")
    LOG_THIRD_PARTY_DEBUG: bool = parse_bool_env("LOG_THIRD_PARTY_DEBUG", False)
    LOG_MAX_SIZE: int = (
        5 * 1024 * 1024
    )  # Max size of a log file before rotation (in bytes)
    LOG_BACKUP_COUNT: int = 3  # Number of backup log files to keep

    # --- API Keys ---
    OPENAI_API_KEY: str | None = os.getenv("OPENAI_API_KEY")
    GEMINI_API_KEY: str | None = os.getenv("GEMINI_API_KEY")

    @classmethod
    def validate_local_tasks(cls) -> None:
        if not (cls.ALLOWED_USER_IDS or cls.ALLOWED_ROLE_IDS):
            raise ConfigurationError(
                "Local tasks require ALLOWED_USER_IDS or ALLOWED_ROLE_IDS."
            )
        cls._validate_pi()

    @classmethod
    def credentials(cls) -> dict[str, str | None]:
        return {
            "DISCORD_TOKEN": cls.DISCORD_TOKEN,
            "OPENAI_API_KEY": cls.OPENAI_API_KEY,
            "GEMINI_API_KEY": cls.GEMINI_API_KEY,
        }

    @classmethod
    def credential_values(cls) -> set[str]:
        return {value for value in cls.credentials().values() if value}

    @classmethod
    def safe_prefix(cls, text: str, limit: int) -> str:
        """Cut before a credential rather than leave a fragment we can't redact."""
        if len(text) <= limit:
            return text
        for value in cls.credential_values():
            start = text.find(value, max(0, limit - len(value) + 1), limit + len(value))
            if 0 <= start < limit:
                limit = start
        return text[:limit]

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
        if cls.PI_ENV_ALLOWLIST & cls.credentials().keys() or not all(
            re.fullmatch("[A-Z_][A-Z0-9_]*", key) for key in cls.PI_ENV_ALLOWLIST
        ):
            raise ConfigurationError(
                "PI_ENV_ALLOWLIST must contain only uppercase variable names, never bot credentials."
            )

    @classmethod
    def pi_child_env(cls) -> dict[str, str]:
        cls._validate_pi()
        secrets = cls.credential_values()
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
        return Path(exe), cls.resolve_pi_workdir()

    @classmethod
    def storage_paths(cls) -> tuple[Path, Path]:
        base = cls.BASE_DIR.resolve()
        data = cls.DATA_DIR.resolve()
        if (
            not cls.DATA_DIR.is_absolute()
            or cls.DATA_DIR.is_symlink()
            or data.is_relative_to(base)
            or base.is_relative_to(data)
            or data.is_relative_to(cls.PI_WORKDIR.resolve() / "jobs")
            or os.path.lexists(data / ".env")
        ):
            raise ConfigurationError("Invalid DATA_DIR")
        return cls.resolve_pi_workdir(), data

    @classmethod
    def resolve_pi_workdir(cls) -> Path:
        """Reading archives does not require Pi or an enabled task runner."""
        try:
            if cls.PI_WORKDIR.is_symlink():
                raise ValueError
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
                    return work
        except (OSError, ValueError, RuntimeError):
            pass
        raise ConfigurationError(
            "PI_WORKDIR must be a directory outside the repo that the bot's user owns, "
            "that nobody else can write to (chmod 700), and that has no .env."
        )

    @classmethod
    def startup_warnings(cls) -> list[str]:
        """Provider-independent warnings; provider key warnings live in the registry."""
        warnings = []
        if unused := [name for name in _REMOVED if os.getenv(name)]:
            warnings.append(f"No longer used, please remove: {', '.join(unused)}.")
        if not cls.WAKE_WORD_MODEL_PATH.is_file():
            warnings.append(
                "No model file at WAKE_WORD_MODEL_PATH. The wake word won't work. "
                "Use Join instead."
            )
        budget_ms = cls.LIVE_START_TIMEOUT_S * 1000
        if cls.LIVE_PREROLL_MAX_MS < budget_ms:
            warnings.append(
                f"LIVE_PREROLL_MAX_MS={cls.LIVE_PREROLL_MAX_MS} is shorter than the "
                f"Live startup budget ({budget_ms:g} ms from LIVE_START_TIMEOUT_S). "
                "On a slow start, you may need to ask again."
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
        if cls.TASK_APPROVAL not in ("off", "owner"):
            raise ConfigurationError("TASK_APPROVAL must be off or owner.")
        if not cls.DISCORD_TOKEN:
            raise ConfigurationError(
                "DISCORD_TOKEN environment variable not set or empty."
            )

        if not cls.COMMAND_PREFIX.strip():
            raise ConfigurationError("COMMAND_PREFIX must not be blank.")
        if len(cls.COMMAND_PREFIX) > 32:  # It is all over the status card.
            raise ConfigurationError("COMMAND_PREFIX must have at most 32 characters.")
        if cls.REACTION_GRANT_CONSENT.replace("\ufe0f", "") == "🎙":
            raise ConfigurationError(
                "REACTION_GRANT_CONSENT cannot be the old microphone. Choose another emoji."
            )

        if cls.LIVE_SPEECH_EAGERNESS not in {"", "low", "medium", "high"}:
            raise ConfigurationError(
                "LIVE_SPEECH_EAGERNESS must be empty, low, medium or high."
            )

        # AI_SERVICE_PROVIDER, and what local tasks need if it can have them, are
        # validated by src.ai_services.registry (validate_selected_provider) at startup.

        # Validate logging configuration
        parse_log_level("LOG_LEVEL", cls.LOG_LEVEL)
        parse_log_level("LOG_CONSOLE_LEVEL", cls.LOG_CONSOLE_LEVEL)


Config.validate()  # Validate configuration on import
