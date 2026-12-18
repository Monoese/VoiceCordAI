# AGENTS.md

Project guide for coding and review agents working in **VoiceCordAI**.

## Project Overview

VoiceCordAI is a Python 3.13 (`>=3.13,<3.14`) Discord voice bot managed by `uv` (`pyproject.toml` + `uv.lock`). It supports four AI voice modes switchable at runtime via `/set <provider>`:

| Provider | Mode | Audio I/O | Core Files |
| --- | --- | --- | --- |
| `openai` | Turn-based (OpenAI Realtime) | 24 kHz mono PCM | `src/ai_services/providers/openai/` |
| `gemini` | Turn-based (Gemini Live-1) | 16 kHz in / 24 kHz out | `src/ai_services/providers/gemini/` |
| `openai-live` | Full-duplex Live (`gpt-live-1.2` default) | 24 kHz in/out via in-process PCM ring | `src/ai_services/providers/openai_live/` |
| `gemini-live` | Full-duplex Live (`gemini-live-duplex-1` default) | 16 kHz in / 24 kHz out via in-process PCM ring | `src/ai_services/providers/gemini_live/` |

## Repository Layout

- `main.py` — Entry point, voice/Opus preflight, provider registration, background model advisory check, SIGTERM teardown.
- `src/config/config.py` — Centralized env-backed configuration (`Config`), validation, and startup warnings.
- `src/bot/`
  - `cogs/voice_cog.py` — Slash/prefix commands (`/connect`, `/disconnect`, `/set`, `/hangup`) and voice-state hooks.
  - `state.py` — Per-guild `BotState` & `StateTransitionValidator` (single source of truth for allowed state transitions).
  - `session/guild_session.py` — Session coordinator gluing Discord voice, UI card, consent, Turn sink, and Live runtime.
  - `session/live_window.py` — Pure `LiveWindowPolicy` state machine + async `LiveWindowRuntime` (single-owner calls, soft handoff, timers, sync consent fence).
  - `session/consent.py` — Thread-safe `ConsentRegistry` (wake grants + PTT permits + monotonic consent epoch).
  - `session/conversation_memory.py` — Bounded, consent-fenced continuity memory (`ConversationMemory`).
  - `session/session_ui_manager.py` — Status card rendering and Discord reaction setup.
  - `session/voice_connection_manager.py` — Discord voice connection, `libopus` loading, DAVE patch wiring.
- `src/audio/` — Decoupled audio pipelines:
  - `dave_adapter.py` — Isolation seam over `discord-ext-voice-recv` + `davey` DAVE E2EE decryption.
  - `ingress.py`, `wakeword.py`, `owner_pump.py` — Non-blocking Live capture (RTP arrival guard -> 20 ms owner clock pump / per-user openWakeWord pool).
  - `output.py` — Persistent in-process `PcmOutputSource` & `OutputController` (zero-FFmpeg Live playback, exact sample-counted `played_ms`, barge-in duck/flush).
  - `audio_sinks.py`, `audio_playback.py`, `audio_processor.py` — Legacy Turn-mode capture, FFmpeg playback, and resampling.
- `src/utils/` — Logging setup (`logging_config.py`), wake-word model download (`model_downloader.py`), startup catalog check (`model_catalog.py`).
- `tests/` — Deterministic offline unit, contract, fuzz, and loopback WebSocket integration tests (no live vendor calls).

## Non-Negotiable Invariants

1. **Consent & Privacy Fence**: Unconsented audio must never leave the process. Consent revocation must synchronously fence capture (`gate_close_sync`) and wipe tainted continuity memory before any `await`.
2. **Never Log Secrets or Raw Provider Errors**: Never log API keys, tokens, DAVE `secret_key`, or raw unexpected exception text / provider `error.message` (enforced by `MARKER` privacy tests). Do not add `exc_info=True` to unexpected-exception handlers that are asserted leak-free.
3. **Never Block the Audio Receive Thread or Event Loop**: `VoiceIngress.write()` and `PcmOutputSource.read()` must stay lock-light and O(1) without I/O, resampling, or model loading. Never load ONNX wake-word models on the event loop.
4. **Lock & Background-Task Discipline**: Keep network I/O outside `GuildSession._action_lock`. Do not register long-lived pollers (such as `_turn_phase_task`) in `GuildSession._background_tasks`, which tests `asyncio.gather()`.
5. **Pinned Voice & Wake-Word Dependencies**: `discord.py==2.7.1`, `discord-ext-voice-recv==0.5.2a179`, `davey==0.1.7`, `PyNaCl==1.5.0`, and `openwakeword==0.4.0` are intentionally pinned for Python 3.13 + DAVE + Linux ONNX compatibility. Do not casually bump them without verifying DAVE and Linux CI.
6. **Offline-Only Automated Tests**: Tests must never make real network calls to Discord, OpenAI, or Google. Use loopback fakes (`tests/ai_services/fake_live_server.py`, `fake_gemini_live_server.py`) and stub env vars. Note that a local `.env` may exist; tests that depend on `Config` defaults must `monkeypatch` `Config` explicitly.

## Development & Verification Commands

```bash
# Lint (matches GitHub Actions CI)
uv run --no-sync ruff check --no-cache .

# Full offline test suite (matches GitHub Actions CI; safe with or without local .env)
PYTHONDONTWRITEBYTECODE=1 DISCORD_TOKEN=test OPENAI_API_KEY=test GEMINI_API_KEY=test \
  uv run --no-sync pytest -p no:cacheprovider -q

# Credential-free import smoke check
PYTHONDONTWRITEBYTECODE=1 DISCORD_TOKEN=test uv run --no-sync python -c "import main"
```

## Git & CI Workflow

- Develop and verify on `dev` first; merge to `main` only after `ruff`, full `pytest`, and GitHub Actions (`ci.yml`: `test` + `docker`) are green.
- Keep `git status` clean and never commit `.env`, logs, or scratch files.
