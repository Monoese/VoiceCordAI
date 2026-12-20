# AGENTS.md

Project guide for coding and review agents working in **VoiceCordAI**.

## Project Overview

VoiceCordAI is a Python 3.13 (`>=3.13,<3.14`) Discord voice bot managed by `uv` (`pyproject.toml` + `uv.lock`). It supports four AI voice modes switchable at runtime with the prefix command `/set <provider>` (prefix `COMMAND_PREFIX`, default `/`; there are no `app_commands` slash commands):

| Provider | Mode | Audio I/O | Core Files |
| --- | --- | --- | --- |
| `openai` | Turn-based (OpenAI Realtime) | 24 kHz mono PCM | `src/ai_services/providers/openai/` |
| `gemini` | Turn-based (Gemini Live-1) | 16 kHz in / 24 kHz out | `src/ai_services/providers/gemini/` |
| `openai-live` | Full-duplex Live (`gpt-live-1.2` default) | 24 kHz in/out via in-process PCM ring | `src/ai_services/providers/openai_live/` |
| `gemini-live` | Full-duplex Live (`gemini-live-duplex-1` default) | 16 kHz in / 24 kHz out via in-process PCM ring | `src/ai_services/providers/gemini_live/` |

## Repository Layout

- `main.py` — Entry point, import-time `AI_SERVICE_PROVIDER` fail-fast (`registry.validate_selected_provider`), `provider_specs = PROVIDERS`, voice/Opus preflight, background model advisory check, SIGTERM teardown.
- `src/config/config.py` — Centralized env-backed configuration (`Config`), validation, and startup warnings.
- `src/exceptions.py` — Application exception hierarchy (e.g. `ConfigurationError`).
- `src/core/` — Layer-0 domain types shared by audio and bot (imports only `src.exceptions`):
  - `consent.py` — Thread-safe `ConsentRegistry` (wake grants + PTT permits + monotonic consent epoch), the single consent ledger.
  - `access.py` — Frozen `AccessPolicy` (role/user allow-lists from `ALLOWED_ROLE_IDS` / `ALLOWED_USER_IDS`, open when both are empty) and `Action` (`CONTROL` commands, `INTERACT` consent/PTT/capture). Bot code reads it at check time via `context.current_access_policy()`. Removals are never gated.
  - `recording.py` — `BotStateEnum`, `RecordingMethod`, `RecordingSnapshot`, and the `RecordingStateView` protocol the legacy sink reads.
- `src/bot/`
  - `cogs/voice_cog.py` — Prefix commands (`commands.command`: `/connect`, `/disconnect`, `/set`, `/hangup` with the default prefix) and voice-state/gateway listeners.
  - `state.py` — Per-guild `BotState` and recording snapshot; its consent methods are a view over the session's `ConsentRegistry` (re-exports the `src.core.recording` types).
  - `state_validator.py` — `StateTransitionValidator`, the single source of truth for allowed state transitions.
  - `session/guild_session.py` — Per-guild facade for lifecycle, event routing, reader supervision and synchronous consent fences.
  - `session/context.py` — Frozen `SessionDeps`, shared `SessionFlags`, owned tasks in `TaskRegistry` and per-guild and global wake-word limits in `DetectorBudget`.
  - `session/turn_controller.py` — `TurnController` owns the Turn sink, detectors, recording end, frozen `TurnSubmission`, uploads and reply tracking.
  - `session/live_controller.py` — `LiveModeController` owns Live capture, detectors, PCM output setup, window callbacks and hangup.
  - `session/provider_switcher.py` — `ProviderSwitcher` initializes capture and serializes two-phase provider changes, disclosure resets and capture handoff.
  - `session/notices.py` — `SessionNotices` handles permission checks, display escaping, scheduling and throttling.
  - `session/live_window.py` — Pure `LiveWindowPolicy` state machine + async `LiveWindowRuntime` (single-owner calls, soft handoff, timers, sync consent fence).
  - `session/conversation_memory.py` — Bounded, consent-fenced continuity memory (`ConversationMemory`).
  - `session/session_ui_manager.py` — Status card rendering and Discord reaction setup.
  - `session/interaction_handler.py` — Raw-gateway reaction routing (consent, PTT) into `GuildSession`.
  - `session/ai_service_coordinator.py` — Active provider lifecycle, health, and `/set` candidate staging.
  - `session/voice_connection_manager.py` — Discord voice connection, `libopus` loading, DAVE patch wiring.
- `src/ai_services/`
  - `registry.py` — `PROVIDERS` and `ProviderSpec` define provider identity, labels, key/model env names, factories, settings builders, validation, `min_turn_ms`, catalog endpoints and retention copy. Never import the registry from `src/config/`.
  - `interface.py`, `events.py`, `base_manager.py`, `base_connection.py` — Manager interfaces, Live capabilities and epoch-tagged events, and Turn base classes.
  - `live_uplink.py` — Shared `GatedPcmUplink` for Live provider audio.
  - `model_catalog.py` — Best-effort startup advisory enabled by default with `CHECK_LATEST_MODELS=1`. Uses `httpx2` for one `/models` call per catalog endpoint with a usable key.
  - `providers/<name>/config.py` — Frozen settings such as `OpenAILiveSettings` read `Config` via `from_config()` at manager creation. Avoid import-time snapshots.
- `src/audio/` — Decoupled audio pipelines:
  - `contracts.py` — Zero-dependency shared audio contracts.
  - `dave_adapter.py` — Isolation seam over `discord-ext-voice-recv` + `davey` DAVE E2EE decryption.
  - `ingress.py`, `wakeword.py`, `owner_pump.py` — Non-blocking Live capture (RTP arrival guard -> 20 ms owner clock pump / per-user openWakeWord pool).
  - `wakeword_model.py` — openWakeWord `Model` kwargs, snapshot and full-reset helpers shared by `wakeword.py` and `sinks.py`.
  - `output.py` — Persistent in-process `PcmOutputSource` & `OutputController` (zero-FFmpeg Live playback, exact sample-counted `played_ms`, barge-in duck/flush).
  - `sinks.py`, `playback.py`, `processing.py` — Legacy Turn-mode capture, FFmpeg playback, and resampling.
- `src/utils/` — `logger.py` (logging setup and third-party logger levels), `safe_log.py` (`log_unexpected()`, the only sanctioned unexpected-exception logger for bot/provider code). There is no model downloader.
- `tests/` — Deterministic offline unit, contract, fuzz, and loopback WebSocket integration tests (no live vendor calls). Shared helpers live in `tests/support/`.

## Non-Negotiable Invariants

1. **Consent & Privacy Fence**: Unconsented audio must never leave the process. Consent revocation must synchronously fence capture (`gate_close_sync`) and wipe tainted continuity memory before any `await`.
2. **Never Log Secrets or Exception Text**: Never log API keys, tokens, DAVE `secret_key`, or provider `error.message`. In `src/bot/**` and `src/ai_services/**`, unexpected exceptions are logged only via `src.utils.safe_log.log_unexpected(logger, msg, *args, exc=exc)`, which records the type name plus a ref id and attaches tracebacks only when `LOG_PROVIDER_CONTENT=1`. Never `repr(exc)`, `str(exc)`, f-string/`%` of an exception, `logger.exception`, or `exc_info=`. Enforced by the privacy AST gate in `tests/architecture/test_structure.py` and the runtime `MARKER` tests in `tests/test_privacy_logging.py`.
3. **Never Block the Audio Receive Thread or Event Loop**: `VoiceIngress.write()` and `PcmOutputSource.read()` must stay lock-light and O(1) without I/O, resampling, or model loading. Never load ONNX wake-word models on the event loop.
4. **Lock & Background-Task Discipline** — Keep network I/O outside `GuildSession._action_lock`. `GuildSession.wait_quiescent()` drains tasks and Live callbacks to a fixpoint, excluding the recording timer and turn-phase watcher. Keep other pollers out of `TaskRegistry.background`. `TaskGateway` owns long-running jobs, settle timers and Pi reapers separately; join them with `gateway.wait_settled()` or shielded `aclose()`. Only bounded deliveries/deletes enter `track_control`.
5. **Pinned Voice & Wake-Word Dependencies**: `discord.py==2.7.1`, `discord-ext-voice-recv==0.5.2a179`, `davey==0.1.7`, `PyNaCl==1.5.0`, and `openwakeword==0.4.0` are intentionally pinned for Python 3.13 + DAVE + Linux ONNX compatibility. Do not casually bump them without verifying DAVE and Linux CI.
6. **Offline-Only Automated Tests**: Tests must never make real network calls to Discord, OpenAI, or Google. Use loopback fakes (`tests/ai_services/fake_live_server.py`, `fake_gemini_live_server.py`) and stub env vars. `tests/conftest.py` sets `PYTHON_DOTENV_DISABLED=1` and a dummy `DISCORD_TOKEN` before `src.config` is imported, and restores `Config` after every test; still `monkeypatch` `Config` rather than assigning to it. `ResourceWarning` and unraisable-exception warnings are errors.

## Agent Drift Guards

1. New session behaviour goes into the matching collaborator (`TurnController`, `LiveModeController`, `ProviderSwitcher`, `SessionNotices`). `GuildSession` only routes, owns `_action_lock` and fans out consent fences. Size is ratcheted.
2. `*_locked` means the caller holds `GuildSession._action_lock`. Start each method with `assert self._action_lock.locked(), ...` on the facade or `assert self._deps.lock.locked(), ...` on collaborators. Both refer to the same lock. Rename methods that must run off-lock.
3. No `getattr(obj, "method", None)` probes on types defined in `src/`; declare the method on the Protocol/ABC.
4. Never branch on provider-name strings outside `src/ai_services/` and `src/config/`; read `ProviderSpec` fields via `AIServiceCoordinator.active_spec` / `provider_specs` (AST-gated in `tests/architecture/test_structure.py`).
5. In `src/bot/**` and `src/ai_services/**`, log unexpected exceptions with `log_unexpected(..., exc=exc)` (type name + ref id), never exception text, `repr(exc)`, `logger.exception` or `exc_info=` (invariant 2; AST-gated).
6. Read environment variables only in `src/config/` (enforced by Ruff `TID251`).
7. Legacy Turn audio stack (`sinks.py`, `playback.py`, `processing.py`) is maintenance-only: bug fixes, no features.
8. Put test builders and shared helpers in `tests/support/`. Never import from another `test_*.py`. Name files by behaviour (no `test_phaseN_*` / `test_waveN_*`). Prefer public collaborator attributes such as `session.turns.audio_sink` and `session.live.runtime`. Settle work with `await session.wait_quiescent()`. Only `tests/support/probe.py` may access session internals for `tests/test_session_invariants.py`, `tests/audio/test_ingress_owner_consent.py` and `tests/test_session_interleaving_fuzz.py`.
9. Import only from your own layer or below. The order is `exceptions/core/config/utils → audio → ai_services → bot`. Move shared domain types into `src/core/`. The layering check in `tests/architecture/` has no allowlist.
10. `tests/architecture/test_structure.py` holds ratchets (`GuildSession` size/method count, tests private-access count, cross-test imports, phase-named files). Lower a ratchet constant when you shrink the metric; never raise one to make a change pass.

## Protected (load-bearing) code: do not "simplify"

`LiveWindowPolicy` purity · `ConsentRegistry` publication_lock + sync revoke · `TurnSubmission` freeze + epoch checks ·
`_finish_recording_locked` as sole recording end · owned shielded cleanup · Live `_push` as sole path to `session.push` ·
providers report `type(exc).__name__` · `dave_adapter.py` seam · loopback fake servers.

## Development & Verification Commands

```bash
# Lint (matches GitHub Actions CI; includes SLF001 private access in src/, TID251 env reads, G004 f-string logging, UP)
uv run --no-sync ruff check --no-cache .
uv run --no-sync ruff format --check --no-cache .

# CI also checks types, runs the full offline suite and imports main.
uv run --no-sync pyright
uv lock --check

# tests/conftest.py disables .env and supplies a dummy Discord token.
uv run --no-sync pytest -p no:cacheprovider -q

# Deep session fuzz (default 8 seeds)
VCAI_FUZZ_SEEDS=2000 uv run --no-sync pytest -p no:cacheprovider -q tests/test_session_interleaving_fuzz.py

# Credential-free import smoke check
PYTHON_DOTENV_DISABLED=1 PYTHONDONTWRITEBYTECODE=1 DISCORD_TOKEN=test uv run --no-sync python -c "import main"
```

## Git & CI Workflow

- Develop and verify on `dev` first. Merge to `main` only after `ruff`, `pyright`, full `pytest` and both GitHub Actions jobs (`test` and `docker`) are green.
- Keep `git status` clean and never commit `.env`, logs, or scratch files.
