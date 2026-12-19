# VoiceCordAI - Voice Chat Bot in Discord

![CI](https://github.com/Monoese/VoiceCordAI/actions/workflows/ci.yml/badge.svg)

VoiceCordAI lets you talk to an AI out loud in a Discord voice channel, like a voice assistant that joins your call.

Voice chat with ChatGPT or Gemini normally happens inside their own apps, one person at a time. This bot brings it into Discord, so everyone in the same call can ask it something and hear the answer.

## How It Works

1. You type `/connect`. The bot joins your voice channel and posts a status message.
2. You talk to the AI in one of two ways:
   - **Push-to-talk (🎙️):**
     - *Turn mode (`openai`, `gemini`):* add 🎙️ to record, speak, then **remove 🎙️** to send your turn and hear the reply.
     - *Live full-duplex mode (`openai-live`, `gemini-live`):* add 🎙️ to open a Live call and **keep 🎙️ on** while talking back and forth (you can interrupt mid-reply); remove 🎙️ or send `/hangup` to end the call.
   - **Wake word ("Alexa"):** opt in once with 👂, then say "Alexa". In turn mode the bot records until you pause; in Live mode it opens a full-duplex call that auto-hangs up after 30 s idle.
3. The bot starts in `openai-live` mode (`gpt-live-1.2`) by default. Set `AI_SERVICE_PROVIDER` in `.env` to `openai`, `gemini`, or `gemini-live` to start in another mode. In standby, use `/set <provider>` to switch between all four modes for the current session.

## Getting Started

You can run the bot on your own computer or on a server/VM.

### 1. Prerequisites

- **[uv](https://docs.astral.sh/uv/)** (manages Python 3.13, virtual environment, and locked dependencies automatically via `pyproject.toml` + `uv.lock` + `.python-version`)
- **FFmpeg** (and `libopus` for Discord voice):
  - **Windows**: `winget install -e --id Gyan.FFmpeg`
  - **macOS**: `brew install ffmpeg opus` (Homebrew `libopus.dylib` paths are auto-discovered at startup—no `DYLD_FALLBACK_LIBRARY_PATH` needed)
  - **Debian/Ubuntu**: `sudo apt-get install ffmpeg` (pulls `libopus0`)

You will also need a Discord bot and at least one AI API key.

#### Setting Up API Keys and Discord Bot

1.  **Discord Bot Token:**
    - Go to the [Discord Developer Portal](https://discord.com/developers/applications) and create a "New Application".
    - Go to the "Installation" tab and set the "Install Link" to "None". This ensures you will use a custom-generated invite URL with the correct permissions.
    - Navigate to the "Bot" tab, in "Token" section, click "Reset Token" to obtain a private token and keep it secured.
    - Within "Bot" tab, disable the "Public Bot" option. This is a crucial security step to prevent others from inviting your bot to their servers.
    - Again, within "Bot" tab, enable "Message Content Intent". The bot reads commands from normal chat messages, so it needs this.
    - **Invite the bot to your server:**
      - Go to the "OAuth2" tab and go to the "OAuth2 URL Generator" section.
      - Select `bot` as the scope and ensure `Guild Install` is the selected integration type.
      - In the "Bot Permissions" section, grant the following permissions:
        - `View Channels`
        - `Send Messages`
        - `Add Reactions`
        - `Read Message History` (needed to keep and reconcile the control reactions on the status message)
        - `Connect`
        - `Speak`
      - Make sure you have sufficient permission to invite bot to the server you want to use the bot within.
      - Copy the generated URL and paste it into your browser to add the bot to your server.

2.  **OpenAI API Key:**
    - Obtain your key from the [OpenAI API keys](https://platform.openai.com/api-keys) page.

3.  **Google Gemini API Key:**
    - Obtain your key from [Google AI Studio](https://aistudio.google.com/app/apikey).

### 2. Installation and Configuration

1.  **Clone the repository**
    ```bash
    git clone https://github.com/Monoese/VoiceCordAI
    cd VoiceCordAI
    ```

2.  **Install Python 3.13 and locked dependencies with `uv`**
    ```bash
    uv sync --no-dev
    ```
    *For development (pytest, ruff, pip-audit): run `uv sync`.*

3.  **Configure API keys**
    - Create a file named `.env` in the project's root directory (see `.env.example` for all options).
    - Add your credentials to it like this:
      ```
      DISCORD_TOKEN=your_discord_token
      OPENAI_API_KEY=your_openai_api_key
      GEMINI_API_KEY=your_gemini_api_key
      ```
    You only need the key for the selected provider. A missing key triggers a startup warning and blocks `/connect` or `/set` for that provider. If you only have a Gemini key, set `AI_SERVICE_PROVIDER=gemini` or `AI_SERVICE_PROVIDER=gemini-live`.

    The default models are `OPENAI_REALTIME_MODEL_NAME=gpt-realtime-2.1-mini`, `GEMINI_REALTIME_MODEL_NAME=gemini-live-1`, `LIVE_MODEL=gpt-live-1.2`, and `GEMINI_LIVE_MODEL=gemini-live-duplex-1`. Override them in `.env`.

    With `CHECK_LATEST_MODELS=1` (default), startup requests the model catalog in the background from each vendor with a configured key. The bot logs missing models and newer versions in the same family and tier. It never changes your model selection. Set `CHECK_LATEST_MODELS=0` to skip these requests.

### 3. Running the Bot

```bash
uv run python main.py
```

**Or run it with Docker** (no local Python, `uv`, or FFmpeg needed):

```bash
docker build -t voicecordai .
docker run --env-file .env voicecordai
```

## Usage

### Bot Commands

Type commands as normal chat messages. The prefix is `/` by default and can be changed with `COMMAND_PREFIX` in `.env`. Prefix commands do not appear in Discord's slash-command menu. The bot ignores unknown commands.

| Command | Description | Example |
|---|---|---|
| `/connect` | Joins your voice channel and enters standby mode. | `/connect` |
| `/disconnect` | Leaves the voice channel and resets the bot. | `/disconnect` |
| `/set` | Switches the AI provider (`openai`, `openai-live`, `gemini`, or `gemini-live`) while idle and connected to voice. Calling `/set <current>` while unhealthy reconnects the current provider. | `/set gemini-live` |
| `/hangup` | Ends the current Live conversation window (`openai-live` or `gemini-live`) early while staying connected in voice standby. | `/hangup` |

### Voice Controls

After using `/connect`, the bot posts a status message. Use reactions on that message to control it. There are two ways to start a recording:

1.  **Push-to-Talk (🎙️):**
    - **Turn mode (`openai`, `gemini`):** Add 🎙️ to start recording; **remove 🎙️** to stop and send your audio to the AI.
    - **Live mode (`openai-live`, `gemini-live`):** Add 🎙️ to open a full-duplex Live call and **keep 🎙️ on** while talking and listening; remove 🎙️ (or send `/hangup`) when you want to hang up.

2.  **Wake Word:**
    - Opt in with 👂, then say the wake word ("Alexa").
    - In turn mode, the bot detects when you stop speaking and sends your turn (recordings with no speech are discarded without uploading). In Live mode, it opens an on-demand full-duplex call that automatically hangs up after `LIVE_WINDOW_IDLE_SECONDS` (default 30 s) of silence.
    - To use a custom wake word, set `WAKE_WORD_MODEL_PATH` in `.env` to an [openWakeWord](https://github.com/dscripka/openWakeWord)-compatible `.onnx` file. Relative paths start at the project root. An empty or omitted path uses `assets/wakeword_models/alexa_v0.1.onnx`.
    - The bot enforces `MAX_WAKE_WORD_DETECTORS_PER_GUILD=10` and `MAX_WAKE_WORD_DETECTORS_GLOBAL=25` by default. Both settings accept integers from 1 to 1000. The per-guild cap cannot exceed the global cap.

**Other Controls & Safety Boundaries:**
- **Add 👂 Reaction:** Give consent for the wake word to listen for your voice while you are in the bot's voice channel. You must grant consent to use the wake word feature.
- **Remove 👂 Reaction:** Revoke consent. This takes effect immediately: wake-word detection for you stops, any wake-word recording of you is discarded, and an audio turn of yours that has not finished uploading is stopped before it is completed (a provider connection that already received part of it is reset so it is never answered). If your last turn was already sent, the reply to it is cancelled.
  - *Consent boundary:* audio that already reached the AI provider before you revoked cannot be recalled from the provider; revocation guarantees that nothing more is sent and that no reply to that turn is played. Push-to-talk is an explicit action and is not affected by the 👂 reaction.
- **Clearing / deleting controls:** Clearing the reactions on the status message revokes everyone's consent and stops a push-to-talk recording; the bot then re-adds its reactions. Deleting the status message (or its channel/thread) ends the session immediately.
- **Moving voice channels:** Moving the bot to a different voice channel ends the session immediately so pending audio and conversation context are never carried into another room. Temporary Discord voice reconnects back to the same channel recover automatically.
- **Live Full-Duplex Window Modes (`openai-live` & `gemini-live`):** Opens an on-demand full-duplex conversation window when triggered by wake word or 🎙️ push-to-talk, and auto-hangs up after `LIVE_WINDOW_IDLE_SECONDS` (default 30 s) so idle standby costs $0.
  - **`openai-live`** uses `gpt-live-1.2` with background `responses` delegation + `web_search` (`LIVE_BACKEND_MODEL`, defaulting to `gpt-6-luna`). Set `LIVE_SPEECH_EAGERNESS` to `low`, `medium`, or `high`, or leave it empty for the server default (`medium`).
  - **`gemini-live`** uses Google's `gemini-live-duplex-1` via the Gemini Live Interactions API with built-in `google_search` grounding (`GEMINI_LIVE_VOICE`, defaulting to `Kore`, and server-driven `output.interrupted` barge-in).
  - By default (`LIVE_STORE_SESSIONS=0`), continuity is kept only in local memory (no server-side audio storage); setting `LIVE_STORE_SESSIONS=1` opts into provider session storage for server-side continuity and updates the channel disclosure notice. Switching between turn mode and Live mode — or between `openai-live` and `gemini-live` — revokes prior consent, clears local memory, and posts a fresh status message.

### Live call settings

Both Live providers use `SYSTEM_INSTRUCTION` for short, conversational spoken replies by default. Set your own prompt in `.env`, or use `SYSTEM_INSTRUCTION=` to disable it. A ready cue plays when the call opens if audio output is idle. Set `LIVE_READY_CUE=0` to disable it.

`LIVE_START_TIMEOUT_S=5` allows five seconds for a fresh session to open (maximum 15 seconds). The default `LIVE_PREROLL_MAX_MS=4000` buffers only four seconds of early speech, so a slow start can drop the first words. To cover the full startup timeout, set the buffer to at least 5000 ms for the default timeout. With `LIVE_STORE_SESSIONS=1`, add `LIVE_FORK_TIMEOUT_MS` (1500 ms by default) for a possible retry. The buffer is capped at 10000 ms.

## Development

```bash
uv sync
uv run --no-sync ruff check --no-cache .
uv run --no-sync pytest -p no:cacheprovider -q
```

The test suite is fully offline. `tests/conftest.py` disables `.env` loading and supplies a dummy `DISCORD_TOKEN`, and `ResourceWarning`s fail the run. To fuzz the session coordinator harder, set `VCAI_FUZZ_SEEDS` (default 8), for example `VCAI_FUZZ_SEEDS=2000`.

## Troubleshooting

- **The bot ignores your commands:** check that "Message Content Intent" is enabled in the Discord Developer Portal and that you're using the right prefix.
- **No sound, Opus, or audio errors:** make sure FFmpeg (and on macOS, `brew install opus`) is installed and on your `PATH` (not needed with Docker).
- **"API key is missing" or connect fails when you only have a Gemini key:** set `AI_SERVICE_PROVIDER=gemini` in `.env` and restart the bot. `/set gemini` only works inside an active session, which `/connect` cannot start while the default provider (`openai-live`) has no key.
- **Reactions do nothing:** make sure the bot has `Add Reactions` and `Read Message History` in that channel.

## Acknowledgments

- [OpenAI](https://openai.com/) and [Google Gemini](https://ai.google.dev/)
- [discord.py](https://github.com/Rapptz/discord.py) and [discord-ext-voice-recv](https://github.com/imayhaveborkedit/discord-ext-voice-recv)
- [openWakeWord](https://github.com/dscripka/openWakeWord)

## License & Third-Party Notices

- **Original source code:** MIT License — see [LICENSE.md](LICENSE.md).
- **Bundled & runtime models:** `assets/wakeword_models/alexa_v0.1.onnx` is redistributed unmodified from openWakeWord under **CC BY-NC-SA 4.0** (**NonCommercial**). **Commercial deployments must replace this wake-word model** (or use push-to-talk only). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for full notices and checksums.
