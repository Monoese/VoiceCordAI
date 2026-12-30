# VoiceCordAI

A Discord bot that lets you and your friends talk with an AI in a voice channel.
Everyone there hears the answers. You host it yourself, with your own OpenAI or
Google Gemini API key.

> **You:** “What should we pack for a rainy weekend? Put the list in the chat.”
>
> **You:** “Ask Pi to turn it into a printable checklist.”
> *Keep talking. Pi works in the background and posts the file when it is done.*

Pi is an optional [coding agent](docs/hosting.md#pi) on the computer that runs the bot.

## Use it

First, ask the bot owner to add you in Discord’s `/` menu → `/settings` → **Access**.

1. Join a voice channel and send `/connect` in a text channel. The bot posts a card.
2. Read the card, then press **Join** and talk. Press **Leave** to stop.
3. Or hands-free: add 👂 to the card once, say “Alexa” and wait for the tone. Remove 👂
   to stop hands-free joining. If you used **Join**, press **Leave**.

| To… | Use |
| --- | --- |
| type instead of talking, while a shared call is on | OpenAI Live: `/say` |
| share a message with the active call (text and links) | right-click → Apps → **Give to AI** |
| give Pi a message or files | right-click → Apps → **Give to Pi**, or start with @bot and a request |
| give Pi a task, change it or continue it without joining voice | `/task`, `/tell`, **Continue** |
| switch the model, or turn Pi on and off, for everyone | `/set` |
| change the voice or auto-leave timers | `/settings` in Discord’s `/` menu |
| leave the call yourself | **Leave** or `/hangup` |
| make the bot forget the conversation | `/clear` |
| leave voice for everyone, keeping tasks | `/disconnect` |
| stop one or all Pi tasks | `/cancel` |

`/help` has the rest, `/help zh` in Chinese. All commands are in Discord's `/` menu
and also work as chat messages.

Both `openai-live` (the default) and `gemini-live` share one call.
Pi works by text even before `/connect`. Only `openai-live` also takes voice tasks.
Tasks are shared across the server with everyone who has access. The bot keeps ordinary task files
and memory on its computer for 7 days after use. **Keep** saves them indefinitely;
**Stop keeping** restarts the 7 days. Restarting the bot interrupts active tasks.
For [registered projects](docs/hosting.md#git-projects), each task gets its own Git
worktree. These tasks never expire.

## What to know before you join

- Being in the voice channel sends nothing to an AI. Only people who pressed **Join**
  or said “Alexa” are heard. The bot detects “Alexa” locally when you have 👂
  or are in the call, including after **Join** without 👂.
- 👂 or **Join** is your agreement for the session. It covers every AI company the
  card names, and Pi if somebody turns it on.
- Everyone shares one conversation, held in RAM only. Leaving stops your microphone, but what you said stays
  until `/clear` or the end of the session. Discord messages and what the AI companies have
  already received are not deleted.
- An open call can cost money even while nobody speaks. The bot connects only when needed:
  for a call, or for a moment to tell people what Pi found or wants to know.

## Host it

You need [uv](https://docs.astral.sh/uv/), the Opus library (`brew install opus` on macOS,
`sudo apt install libopus0` on Debian and Ubuntu), an API key, and
[a Discord bot of your own](docs/hosting.md#discord).

```sh
git clone https://github.com/Monoese/VoiceCordAI
cd VoiceCordAI
uv sync --locked --no-dev
```

Create a file named `.env` there with your own values, and keep it private:

```dotenv
DISCORD_TOKEN=your_discord_bot_token
OPENAI_API_KEY=your_openai_api_key
```

For Gemini use `GEMINI_API_KEY=…` instead of the OpenAI line. Only the Discord application
owner (team owner for a team) has access at first. Use **Access** in each server’s `/settings` menu. The bot remembers the model and Pi switch you choose with `/set`.

**Is Pi installed on this computer?** Then everyone you allow can turn it on and run commands
there. Read [about Pi](docs/hosting.md#pi) before you add anyone.

```sh
uv run --no-sync python main.py
```

More: [Docker, running it permanently, Pi, access, and what to do when something
fails](docs/hosting.md) · [all settings](.env.example)

## License

The code is under the [MIT License](LICENSE.md). The included “Alexa” model is for
**noncommercial use only** (CC BY-NC-SA 4.0): replace it before any commercial use.
[Credits and notices](THIRD_PARTY_NOTICES.md) · [Development](AGENTS.md)
