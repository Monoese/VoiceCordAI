# VoiceCordAI - Voice Chat Bot in Discord

![CI](https://github.com/Monoese/VoiceCordAI/actions/workflows/ci.yml/badge.svg)

VoiceCordAI lets you talk to an AI out loud in a Discord voice channel, like a voice assistant that joins your call.

Voice chat with ChatGPT or Gemini normally happens inside their own apps, one person at a time. This bot brings it into Discord, so everyone in the same call can ask it something and hear the answer.

## How It Works

1. You type `/connect`. The bot joins your voice channel and posts a status message.
2. You start a turn in one of two ways:
   - **Push-to-talk:** add the 🎙️ reaction to the status message, speak, then remove the reaction.
   - **Wake word:** say "Alexa". The bot records until you stop talking. It only listens for the wake word from people who opted in with the 👂 reaction.
3. When the recording ends, the bot sends it to OpenAI's or Google's real-time voice model and plays the spoken reply back into the channel.
4. Starting a new turn while the bot is still talking cuts off the current reply.

You can switch between OpenAI and Gemini at any time with `/set`.

## Getting Started

You can run the bot on your own computer or on a server/VM.

### 1. Prerequisites

- **Python 3.13** (tested on Linux `x86_64`/`aarch64` and macOS 14+ on Apple Silicon)
- **FFmpeg**:
  - **Windows**: `winget install -e --id Gyan.FFmpeg`
  - **macOS**: `brew install ffmpeg`
  - **Debian/Ubuntu**: `sudo apt-get install ffmpeg`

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
        - `Read Message History` (needed to keep the control reactions on the status message)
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

2.  **Create and activate a virtual environment**
    ```bash
    # macOS/Linux
    python -m venv .venv
    source .venv/bin/activate

    # Windows
    py -m venv .venv
    .\.venv\Scripts\activate
    ```
    *You should see `(.venv)` at the beginning of your command prompt.*

3.  **Install dependencies**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Configure API keys**
    - Create a file named `.env` in the project's root directory (see `.env.example` for all options).
    - Add your credentials to it like this:
      ```
      DISCORD_TOKEN=your_discord_token
      OPENAI_API_KEY=your_openai_api_key
      GEMINI_API_KEY=your_gemini_api_key
      ```
    *You only need one of `OPENAI_API_KEY` or `GEMINI_API_KEY`. The bot starts with OpenAI by default. If you only have a Gemini key, also add `AI_SERVICE_PROVIDER=gemini`.*

    *Optional model overrides (defaults shown): `OPENAI_REALTIME_MODEL_NAME=gpt-realtime-2.1-mini` and `GEMINI_REALTIME_MODEL_NAME=gemini-4-live`.*

### 3. Running the Bot

With your virtual environment still activated:

```bash
# macOS/Linux
python main.py

# Windows
py main.py
```

**Or run it with Docker** (no local Python or FFmpeg needed):

```bash
docker build -t voicecordai .
docker run --env-file .env voicecordai
```

## Usage

### Bot Commands

Commands are typed as normal chat messages. The prefix is `/` by default and can be changed with `COMMAND_PREFIX` in `.env`. These are not Discord's built-in slash commands, so they won't show up in the slash-command menu.

| Command | Description | Example |
|---|---|---|
| `/connect` | Joins your voice channel and enters standby mode. | `/connect` |
| `/disconnect` | Leaves the voice channel and resets the bot. | `/disconnect` |
| `/set` | Sets the AI provider (`openai` or `gemini`). | `/set openai` |

### Voice Controls

After using `/connect`, the bot posts a status message. Use reactions on that message to control it. There are two ways to start a recording:

1.  **Push-to-Talk:**
    - **Add 🎙️ Reaction:** Start recording your voice.
    - **Remove 🎙️ Reaction:** Stop recording and send your audio to the AI.

2.  **Wake Word:**
    - Say the wake word ("Alexa") to start recording.
    - The bot will automatically detect when you stop speaking and send your audio to the AI.
    - *Note: You can use a custom wake word by replacing the file in `assets/wakeword_models` with any model compatible with [openWakeWord](https://github.com/dscripka/openWakeWord).*

**Other Controls:**
- **Add 👂 Reaction:** Give consent for the wake word to listen for your voice. You must grant consent to use the wake word feature.
- **Remove 👂 Reaction:** Revoke consent. This takes effect immediately: wake-word detection for you stops, any wake-word recording of you is discarded, and an audio turn of yours that has not finished uploading is stopped before it is completed (a provider connection that already received part of it is reset so it is never answered). If your last turn was already sent, the reply to it is cancelled.
  - *Consent boundary:* audio that already reached the AI provider before you revoked cannot be recalled from the provider; revocation only guarantees that nothing more is sent and that no reply to that turn is played. Push-to-talk is an explicit action and is not affected by the 👂 reaction.
- Clearing the reactions on the status message revokes everyone's consent and stops a push-to-talk recording; the bot then re-adds its reactions. Deleting the status message ends the session.

## Troubleshooting

- **The bot ignores your commands:** check that "Message Content Intent" is enabled in the Discord Developer Portal and that you're using the right prefix.
- **No sound or audio errors:** make sure FFmpeg is installed and on your `PATH` (not needed with Docker).
- **"API key is missing" or connect fails when you only have a Gemini key:** set `AI_SERVICE_PROVIDER=gemini` in `.env` and restart the bot. `/set gemini` only works inside an active session, which `/connect` cannot start while the default provider (OpenAI) has no key.
- **Reactions do nothing:** make sure the bot has `Add Reactions` and `Read Message History` in that channel.

## Acknowledgments

- [OpenAI](https://openai.com/) and [Google Gemini](https://ai.google.dev/)
- [discord.py](https://github.com/Rapptz/discord.py) and [discord-ext-voice-recv](https://github.com/imayhaveborkedit/discord-ext-voice-recv)
- [openWakeWord](https://github.com/dscripka/openWakeWord)

## License

This project is licensed under the MIT License - see the [LICENSE.md](LICENSE.md) file for details.
