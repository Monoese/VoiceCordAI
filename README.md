# VoiceCordAI

![CI](https://github.com/Monoese/VoiceCordAI/actions/workflows/ci.yml/badge.svg)

A self-hosted Discord voice bot that brings OpenAI and Google Gemini voice models into your Discord voice channel, so everyone in the call can hear the conversation.

## Voice Modes

Switch modes anytime while idle with `/set <provider>`, or set the startup default with `AI_SERVICE_PROVIDER` in `.env`:

| Mode (`AI_SERVICE_PROVIDER`) | Style | Default Model | Web Search | Notes |
| --- | --- | --- | --- | --- |
| **`openai-live`** *(default)* | Full-duplex Live | `gpt-live-1.2` + `gpt-6-luna` | Yes (`web_search`) | Natural barge-in, background reasoning delegation, `$0` idle standby |
| **`gemini-live`** | Full-duplex Live | `gemini-live-duplex-1` | Yes (`google_search`) | Natural barge-in, Google Search grounding, `$0` idle standby *(experimental SDK API)* |
| **`gemini`** | Turn-based | `gemini-live-1` | Yes (`google_search`) | Record one turn, pause/release to send |
| **`openai`** | Turn-based | `gpt-realtime-2.1-mini` | No | Record one turn, pause/release to send |

---

## Quick Start

### 1. Install prerequisites

- **[uv](https://docs.astral.sh/uv/)** (automatically manages Python 3.13 and locked dependencies)
- **FFmpeg & `libopus`** (skip if using Docker):
  - **macOS:** `brew install ffmpeg opus` *(Homebrew `libopus` is auto-discovered at startup)*
  - **Debian / Ubuntu:** `sudo apt-get install ffmpeg` *(includes `libopus0`)*
  - **Windows:** `winget install -e --id Gyan.FFmpeg`

<details>
<summary><strong>Discord Bot Setup (step-by-step)</strong></summary>

1. Create an application in the [Discord Developer Portal](https://discord.com/developers/applications).
2. **Installation tab:** set **Install Link** to **None**.
3. **Bot tab:**
   - Click **Reset Token** and save your `DISCORD_TOKEN`.
   - Disable **Public Bot** so strangers cannot invite your bot.
   - Enable **Message Content Intent** (required to read prefix commands).
4. **OAuth2 → URL Generator:** select scope `bot` (`Guild Install`) and permissions:
   `View Channels`, `Send Messages`, `Add Reactions`, `Read Message History`, `Connect`, `Speak`.
5. Open the generated URL to invite the bot to your server.

</details>

### 2. Configure `.env`

```bash
git clone https://github.com/Monoese/VoiceCordAI
cd VoiceCordAI
uv sync --no-dev
```

Create `.env` in the repo root (see [`.env.example`](.env.example) for all options):

```env
DISCORD_TOKEN=your_discord_token
OPENAI_API_KEY=your_openai_api_key
# GEMINI_API_KEY=your_gemini_api_key
```

> **Using Gemini only?** Set `GEMINI_API_KEY=...` and `AI_SERVICE_PROVIDER=gemini-live` (or `gemini`) in `.env`.

### 3. Run

```bash
uv run python main.py
```

Or run with **Docker** (no local Python, `uv`, or FFmpeg needed):

```bash
docker build -t voicecordai .
docker run --env-file .env voicecordai
```

---

## How to Use

### Commands

> **Prefix commands, not Discord slash commands:** send `/connect` as a normal chat message. It will **not** appear in Discord's `/` autocomplete menu. (Change the prefix with `COMMAND_PREFIX` in `.env`; unknown commands are ignored.)

| Command | What it does |
| --- | --- |
| `/connect` | Joins your voice channel and posts the status card in standby (`$0` idle in Live modes). |
| `/disconnect` | Leaves the voice channel and ends the session. |
| `/set <provider>` | Switches between `openai-live`, `gemini-live`, `gemini`, `openai` while idle. Calling `/set <current>` reconnects an unhealthy provider. |
| `/hangup` | Ends the current Live call early while staying in voice standby. |

### Voice Controls (Reactions on the Status Card)

| Action | In Live mode (`openai-live`, `gemini-live`) | In Turn mode (`openai`, `gemini`) |
| --- | --- | --- |
| **🎙️ Push-to-Talk** | Add 🎙️ to open a call and **keep it on** while conversing (interrupt anytime). Remove 🎙️ or send `/hangup` to end. | Add 🎙️ to record; **remove 🎙️** to send your turn and hear the reply. |
| **👂 + say `"Alexa"`** | Add 👂 once to opt in, then say `"Alexa"`. Auto-hangs up after 30 s of silence (`$0` while idle). | Add 👂 once, say `"Alexa"`, speak; auto-sends when you pause. |

**Good to know in Live mode:**
- **One speaker at a time (soft handoff):** a Live call serves one speaker at a time so background voices don't hijack it. If another user says `"Alexa"` or clicks 🎙️, the bot notifies them and hands off automatically after ~8 s of quiet (or immediately on `/hangup`).
- **Standby costs `$0`:** Live sessions open on demand and auto-close after `LIVE_WINDOW_IDLE_SECONDS` (default 30 s; hard cap 15 min).
- **Lit 🎙️ after auto-hangup:** Discord does not let the bot remove your reaction without `Manage Messages`. If a Live call auto-closed or ended via `/hangup`, **remove and re-add 🎙️** to start the next call.

---

## Privacy, Access Control & Safety

- **Opt-in consent (👂):** wake-word listening is off per user until they add 👂. Removing 👂 immediately stops listening, fences any in-flight audio/window, and wipes that user's local continuity memory.
- **No server audio storage by default:** `LIVE_STORE_SESSIONS=0` keeps short-term continuity in local RAM only. Switching between Turn and Live, or between OpenAI and Gemini in either mode, revokes prior consent, clears memory, and posts a fresh status card (re-add 👂 on the new card).
- **Optional role / user allow-list:** leave `ALLOWED_ROLE_IDS` and `ALLOWED_USER_IDS` empty to allow everyone in the server. Set either to comma-separated Discord IDs to restrict commands and voice interaction — everyone else is ignored silently (removing an existing reaction always works).
- **Fail-closed boundaries:** clearing status reactions revokes consent/PTT; deleting the status message or moving the bot to another voice channel ends the session immediately.

---

## Configuration

Common settings in `.env` (boolean flags accept `1/0`, `true/false`, `yes/no`, `on/off`):

| Variable | Default | Purpose |
| --- | --- | --- |
| `AI_SERVICE_PROVIDER` | `openai-live` | Startup mode (`openai-live`, `gemini-live`, `gemini`, `openai`) |
| `ALLOWED_ROLE_IDS` / `ALLOWED_USER_IDS` | *(empty = open)* | Comma-separated Discord role or user IDs allowed to control/use the bot |
| `LIVE_MODEL` / `LIVE_VOICE` | `gpt-live-1.2` / `marin` | OpenAI Live model and voice (`LIVE_SPEECH_EAGERNESS`: `low`/`medium`/`high`) |
| `GEMINI_LIVE_MODEL` / `GEMINI_LIVE_VOICE` | `gemini-live-duplex-1` / `Kore` | Gemini Live model and voice |
| `SYSTEM_INSTRUCTION` | *(short spoken prompt)* | Spoken reply style for Live modes (set empty `SYSTEM_INSTRUCTION=` to disable) |
| `COMMAND_PREFIX` | `/` | Prefix for chat commands |

<details>
<summary><strong>Advanced Configuration (budgets, wake word, privacy, catalog checks)</strong></summary>

See [`.env.example`](.env.example) for the complete annotated list, including:
- **Live budgets & cues:** `LIVE_WINDOW_IDLE_SECONDS=30`, `LIVE_WINDOW_MAX_SECONDS=900`, `LIVE_READY_CUE=1`, `LIVE_START_TIMEOUT_S=5`, `LIVE_PREROLL_MAX_MS=5000`, `LIVE_STORE_SESSIONS=0`, `LIVE_CONTEXT_SCOPE=user`
- **Wake word:** `WAKE_WORD_MODEL_PATH` (custom openWakeWord `.onnx`, relative to repo root), `MAX_WAKE_WORD_DETECTORS_PER_GUILD=10`, `MAX_WAKE_WORD_DETECTORS_GLOBAL=25`
- **Model catalog advisory:** `CHECK_LATEST_MODELS=1` checks vendor `/models` in the background at startup and logs advice only (never auto-switches; set `0` to disable)
- **Turn models & timeouts:** `OPENAI_REALTIME_MODEL_NAME`, `GEMINI_REALTIME_MODEL_NAME`, `GEMINI_ENABLE_GOOGLE_SEARCH`, `MAX_RECORDING_SECONDS=120`

</details>

---

## Troubleshooting

- **Bot ignores `/connect`:** verify **Message Content Intent** is enabled in the Discord Developer Portal, check `COMMAND_PREFIX`, and check `ALLOWED_ROLE_IDS` / `ALLOWED_USER_IDS` (unauthorized users are ignored silently).
- **No sound / `libopus` / FFmpeg errors:** install FFmpeg and `opus` (`brew install ffmpeg opus` on macOS) and ensure they are on `PATH`, or use Docker.
- **"API key is missing" with Gemini only:** set `AI_SERVICE_PROVIDER=gemini-live` (or `gemini`) in `.env` and restart.
- **Reactions do nothing:** verify the bot has `Add Reactions` and `Read Message History` in that channel. If 🎙️ stayed lit after a Live call ended, remove and re-add it.
- **Wake word stopped working after `/set`:** cross-mode / cross-vendor switches post a new status card and reset consent — add 👂 on the new card.

---

## Development

```bash
uv sync
uv run --no-sync ruff check --no-cache .
uv run --no-sync ruff format --check --no-cache .
uv run --no-sync pyright
uv run --no-sync pytest -p no:cacheprovider -q
```

All tests run offline (`tests/conftest.py` disables `.env` loading and treats `ResourceWarning` as an error). For deeper session concurrency fuzzing, run `VCAI_FUZZ_SEEDS=2000 uv run --no-sync pytest -p no:cacheprovider -q tests/test_session_interleaving_fuzz.py`.

## Acknowledgments & License

- Built with [OpenAI](https://openai.com/), [Google Gemini](https://ai.google.dev/), [discord.py](https://github.com/Rapptz/discord.py), [discord-ext-voice-recv](https://github.com/imayhaveborkedit/discord-ext-voice-recv), and [openWakeWord](https://github.com/dscripka/openWakeWord).
- **Original source code:** MIT License — see [LICENSE.md](LICENSE.md).
- **Bundled wake-word model:** `assets/wakeword_models/alexa_v0.1.onnx` is redistributed unmodified from openWakeWord under **CC BY-NC-SA 4.0** (**NonCommercial**). **Commercial deployments must replace this wake-word model** (or use push-to-talk only). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for full notices and checksums.
