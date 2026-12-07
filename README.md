# VoiceCordAI - Voice Chat Bot in Discord

![CI](https://github.com/Monoese/VoiceCordAI/actions/workflows/ci.yml/badge.svg)

A Discord bot that enables voice chat with AI from providers like OpenAI and Google Gemini, directly within a Discord voice channel.

## Features

- Voice interaction with AI using wake-word and push-to-talk.
- Support for multiple providers (OpenAI GPT-4, Google Gemini).
- Simple, reaction-based controls for interacting with the bot.
- Privacy-focused with an opt-in consent model for voice recording.
- Switch between AI providers on-the-fly with a command.

## Technical Highlights

- **Concurrent Session Management**: Per-guild isolation with dedicated `GuildSession` instances prevents state leaks between Discord servers
- **Thread-Safe Audio Pipeline**: Bridges Discord's synchronous audio thread with asyncio using `run_coroutine_threadsafe` and atomic state capture to prevent race conditions
- **Provider-Agnostic AI Interface**: Abstract base classes enable runtime switching between OpenAI Realtime and Gemini Live APIs
- **Resilient Connections**: Exponential backoff reconnection (1s→30s cap) with graceful shutdown handling
- **Dual Audio Processing**: Strategy pattern with stateful streaming (audioop) and batch quality (pydub) processors
- **Containerized Deployment**: Docker support with Python runtime and FFmpeg bundled in the image

## Getting Started

Follow these steps to set up and run the bot on your local machine or a virtual machine (VM).

### 1. Prerequisites

Before you begin, ensure you have the following software installed:

- **Python 3.13** (supported target for Linux `x86_64`/`aarch64` and macOS 14+ `arm64`, as required by `onnxruntime==1.32.0`)
- **FFmpeg**:
  - **Windows**: `winget install -e --id Gyan.FFmpeg`
  - **macOS**: `brew install ffmpeg`
  - **Debian/Ubuntu**: `sudo apt-get install ffmpeg`

You will also need to gather API keys and set up your Discord bot.

#### Setting Up API Keys and Discord Bot

1.  **Discord Bot Token:**
    - Go to the [Discord Developer Portal](https://discord.com/developers/applications) and create a "New Application".
    - Go to the "Installation" tab and set the "Install Link" to "None". This ensures you will use a custom-generated invite URL with the correct permissions.
    - Navigate to the "Bot" tab, in "Token" section, click "Reset Token" to obtain a private token and keep it secured.
    - Within "Bot" tab, disable the "Public Bot" option. This is a crucial security step to prevent others from inviting your bot to their servers.
    - Again, within "Bot" tab, enable "Message Content Intent".
    - **Invite the bot to your server:** 
      - Go to the "OAuth2" tab and go to the "OAuth2 URL Generator" section.
      - Select `bot` as the scope and ensure `Guild Install` is the selected integration type.
      - In the "Bot Permissions" section, grant the following permissions:
        - `View Channels`
        - `Send Messages`
        - `Add Reactions`
        - `Connect`
        - `Speak`
      - Make sure you have sufficient permission to invite bot to the server you want to use the bot within.
      - Copy the generated URL and paste it into your browser to add the bot to your server.

2.  **OpenAI API Key:**
    - Obtain your key from the [OpenAI API keys](https://platform.openai.com/api-keys) page.

3.  **Google Gemini API Key:**
    - Obtain your key from [Google AI Studio](https://aistudio.google.com/app/apikey).

### 2. Installation and Configuration

1.  **Clone the Repository**
    ```bash
    git clone https://github.com/Monoese/VoiceCordAI
    cd VoiceCordAI
    ```

2.  **Set Up a Virtual Environment**
    Create and activate a virtual environment in the project directory.

    **On Windows:**
    ```bash
    # Create the environment
    py -m venv .venv
    # Activate it
    .\.venv\Scripts\activate
    ```

    **On macOS/Linux:**
    ```bash
    # Create the environment
    python -m venv .venv
    # Activate it
    source .venv/bin/activate
    ```
    *You should see `(.venv)` at the beginning of your command prompt.*

3.  **Install Dependencies**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Configure API Keys**
    - Create a file named `.env` in the project's root directory.
    - Add your credentials to it like this:
      ```
      DISCORD_TOKEN=your_discord_token
      OPENAI_API_KEY=your_openai_api_key
      GEMINI_API_KEY=your_gemini_api_key
      ```
    *Note: The bot requires at least one API key (`OPENAI_API_KEY` or `GEMINI_API_KEY`) to function. You do not need to provide both.*
    *Optional model overrides (defaults shown): `OPENAI_REALTIME_MODEL_NAME=gpt-realtime-2.1-mini` and `GEMINI_REALTIME_MODEL_NAME=gemini-4-live` (see `.env.example`).*

### 3. Running the Bot

This project can be run locally or on a server/VM. With your virtual environment still activated, start the bot.

**On Windows:**
```bash
py main.py
```

**On macOS/Linux:**
```bash
python main.py
```

## Usage

### Bot Commands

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
- **Add 👂 Reaction:** Give or revoke consent for your voice to be recorded. You must grant consent to use the wake word feature.

## Running with Docker

If you prefer containerized deployment:

1. **Build the image:**
   ```bash
   docker build -t voicecordai .
   ```

2. **Run the container:**
   ```bash
   docker run --env-file .env voicecordai
   ```

   Or with individual environment variables:
   ```bash
   docker run -e DISCORD_TOKEN=xxx -e OPENAI_API_KEY=xxx voicecordai
   ```

## Troubleshooting

If you encounter issues, please verify that:
- Your virtual environment is active (you see `(.venv)` in your terminal).
- All dependencies from `requirements.txt` are installed.
- The `.env` file exists and contains valid API keys.
- The bot was invited to your server with the correct permissions (see Step 1).
- You are in the project's root directory when running the bot.

## Acknowledgments

- [OpenAI](https://openai.com/)
- [Google Gemini](https://ai.google.dev/)
- [discord.py](https://github.com/Rapptz/discord.py)
- [discord-ext-voice-recv](https://github.com/imayhaveborkedit/discord-ext-voice-recv)
- [openWakeWord](https://github.com/dscripka/openWakeWord)
- [webrtcvad-wheels](https://github.com/wiseman/py-webrtcvad-wheels)
- [NumPy](https://numpy.org/)

## License

This project is licensed under the MIT License - see the [LICENSE.md](LICENSE.md) file for details.
