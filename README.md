# VoiceCordAI

![CI](https://github.com/Monoese/VoiceCordAI/actions/workflows/ci.yml/badge.svg)

A self-hosted Discord voice bot that brings OpenAI and Google Gemini voice models into your Discord voice channel, so everyone in the call can hear the conversation.

## Voice Modes

Switch with `/set <provider>`, or set the startup default with `AI_SERVICE_PROVIDER` in `.env`:

| Mode (`AI_SERVICE_PROVIDER`) | Style | Default Model | Web Search | Notes |
| --- | --- | --- | --- | --- |
| **`openai-live`** *(default)* | One call for everybody | `gpt-live-1.2` + `gpt-6-luna` | Yes (`web_search`) | Press **Join** and talk with the AI and each other, `$0` idle standby |
| **`gemini-live`** | One call for everybody | `gemini-live-duplex-1` | Off by default | The same *(experimental SDK API; Google says it is optimized for English)* |
| **`gemini`** | Press, ask, listen | `gemini-live-1` | Off by default | Release push-to-talk to get the answer |
| **`openai`** | Press, ask, listen | `gpt-realtime-2.1-mini` | No | Release push-to-talk to get the answer |

Google Search is off because Google wants its search suggestions shown to whoever asked, which the bot does not do yet. Google's Gemini API terms are written for professional use by adults; check that they fit yours.

---

## Quick Start

### 1. Install prerequisites

- **[uv](https://docs.astral.sh/uv/)** (automatically manages Python 3.13 and locked dependencies)
- **`libopus`** (skip if using Docker):
  - **macOS:** `brew install opus` *(found automatically at startup)*
  - **Debian / Ubuntu:** `sudo apt-get install libopus0`

<details>
<summary><strong>Discord Bot Setup (step-by-step)</strong></summary>

1. Create an application in the [Discord Developer Portal](https://discord.com/developers/applications).
2. **Installation tab:** set **Install Link** to **None**.
3. **Bot tab:**
   - Click **Reset Token** and save your `DISCORD_TOKEN`.
   - Disable **Public Bot** so strangers cannot invite your bot.
   - Enable **Message Content Intent** (required to read prefix commands).
4. **OAuth2 → URL Generator:** select `bot` and `applications.commands` (`Guild Install`) and permissions:
   `View Channels`, `Send Messages`, `Add Reactions`, `Read Message History`, `Connect`, `Speak`.
   For `/connect` in a thread, grant `Send Messages in Threads` instead of `Send Messages`. Grant `Attach Files` for long answers; without it they are cut.
5. Open the generated URL to invite the bot to your server.

**Already installed?** Update and restart the bot. It registers commands for all
servers at login. Discord normally includes `applications.commands` with `bot`,
so you shouldn't need a new invite. If the installation lacks that scope,
use the invite above to authorize it again.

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
uv run --no-sync python main.py
```

Or run with **Docker** (no local Python, `uv` or `libopus` needed):

```bash
docker build -t voicecordai .
docker run --env-file .env voicecordai
```

<details>
<summary><strong>Run it permanently on Linux (systemd)</strong></summary>

1. Edit the account and the two paths in [`deploy/voicecordai.service`](deploy/voicecordai.service). For local tasks, use the account that is logged in to Pi, and make sure `PATH` contains the folders of `pi` and `node`.
2. Set `LOG_FILE=` in `.env`: systemd keeps the output itself.
3. Start it now and at every boot:

   ```bash
   sudo cp deploy/voicecordai.service /etc/systemd/system/
   sudo systemctl daemon-reload
   sudo systemctl enable --now voicecordai
   journalctl -u voicecordai -f    # follow the log
   ```

Before using local tasks, check as that account, with the `PATH` of the unit, that Pi starts and is logged in: `sudo -u voicecord -H env PATH=/usr/local/bin:/usr/bin:/bin pi`.

Update, as the account that owns the folder: `git pull && uv sync --locked --no-dev`, then `sudo systemctl restart voicecordai`.

</details>

---

## How to Use

### Commands

Type `/` and choose a command from Discord's menu, or send it as a chat message.
Only chat messages use `COMMAND_PREFIX` (default `/`). If the menu hasn't updated
yet or registration failed, the text commands still work.

| Command | What it does |
| --- | --- |
| `/connect` | Joins your voice channel and posts the status card in standby (`$0` while idle). |
| `/disconnect` | Stops all tasks, leaves voice and ends the session. |
| `/set <provider> [cloud\|local]` | Switch even during a call. Shared → shared reconnects everyone. Other changes end the call: say “Alexa”, press 🎙️ again or Join. |
| `/hangup` | `openai-live`, `gemini-live`: takes only you out of the shared call. `openai`, `gemini`: stops only your own turn, including a waiting question. With every model it also cancels your pending "Alexa" and opts you out of task announcements. Works even if you lost access. The bot stays in the channel. |
| `/clear` | Forgets the shared conversation. In a shared call everybody stays and the bot connects again, because the old connection knows the conversation. In `openai` and `gemini` a running call ends, and a question that waits for its turn is dropped. Consent, running tasks and posted cards stay. |
| `/brain [cloud\|local]` | Inspect or switch task mode. Same call rules as `/set`. |
| `/say <text>` | From the voice channel, type into an active shared call without turning on your mic. Everyone hears the answer. |
| `/task <request>` | Give Pi a public task in local mode, even outside voice. The card names you. |
| `/tell <number> <text>` | Answer an open question, otherwise change the task. Card replies work too. |
| `/cancel [number]` | Stop a task by its card number, or choose one. Anyone with access can do this. |
| `/settings` | Show effective session settings without secrets, paths or allowlists. |
| `/help` | List providers, modes and commands, even before connecting. |

All four models can speak a short answer and post details in the status channel. Everyone there can read them, even after `/clear`. Changing connections cancels pending posts, not tasks.

### Background tasks

- **Cloud** (default): `openai-live` always needs `LIVE_BACKEND_MODEL` for text posts, even with web search off. Set `LIVE_ENABLE_WEB_SEARCH=1` to let it search the web too.
- **Local** (`openai-live`, `openai`, `gemini`): install and authenticate Pi on a dedicated POSIX host. Set `ALLOWED_USER_IDS` or `ALLOWED_ROLE_IDS` to trusted people. Use `/brain local`, or start with `DELEGATION_MODE=local`. `gemini-live` stays cloud-only; switching back restores your preference.
- **Trust boundary:** anybody's words can influence what runs with the host account's privileges. This is **not a sandbox**. Pi can use its profile, credentials, extensions, tools, files and network. Its models may be remote and have their own retention policies.
- You can ask for several tasks at once. The model answers briefly without waiting. **Everyone who can see the card channel** can read the request, changes, questions, answers, files and result. Pi gets the posted request, changes and answers (up to 1,900 characters each), not the conversation. `--append-system-prompt` keeps Pi's own instructions and tools and asks for the request's language, the answer itself in one or two short sentences suitable for reading aloud in the first paragraph, then details, and no credentials. In Pi 1.12.0 this option replaces the host’s `APPEND_SYSTEM.md` additions.
- Pi can ask up to five questions (10 minutes each) and post up to five files per task. Files aren't scanned for secrets. Answer publicly or Skip; in owner mode only the owner can do either. Questions enter shared history and may be read aloud like results.
- In **`openai-live`**, join by button or "Alexa" before the task finishes to hear its result. The whole channel can hear it. In a call the bot looks for a pause for up to 15 seconds and waits for any pending or playing answer. Even after a silence timeout it can briefly reconnect to tell the result **without sending anyone’s voice**. This connection costs money and ends on its own. Check the card if you miss it.
- **Leave** or `/hangup` opts you out, even after a timeout. Removing 👂 does too if you joined by "Alexa" and not by button. Others may still hear the result. If nobody waiting is still in the voice channel when the bot can announce, it skips the announcement.
- The same short line, with the start of the request and the first paragraph of the result, checked for secrets, goes into the shared conversation. Repeats via the voice AI within a minute return that line unless the task changed. Local-mode voice models can look up tasks in this conversation (including the last 20 finished) and send changes. You can ask “Is it done?” in a later call, even on another model. After `/clear`, you can still type changes, but the voice models forget the task.
- `TASK_APPROVAL=off` (default) starts work after posting the card. With `owner`, only the application owner or team owner can press Run or Reject, within 15 minutes. If the owner is unknown, nothing runs. Waiting tasks reserve slots.
- Hangup, leaving voice, withdrawing consent, connection loss, `/set` and `/brain cloud` do not stop existing work. Empty-room departure waits for running jobs, not approvals, then restarts its countdown. Up to 10 changes per task; only the owner can change it in owner mode. Check each note for delivery. Cancellation and session end stop work but cannot undo actions or stop detached processes.
- Operator settings in `.env.example`: `PI_COMMAND` is a bare executable or absolute path (no flags), `PI_MODEL` optionally selects `provider/model`. Unset any inherited unqualified `PI_MODEL` before using local mode. Cloud startup ignores Pi settings. `PI_ENV_ALLOWLIST` copies only variables inherited **before** dotenv, never bot credentials; include HOME and a PATH with Node. `PI_WORKDIR` defaults to `~/.voicecordai/pi-work` (created private); pre-create custom absolute directories outside the repo, owned by the service user, not group/world writable, without a .env file. Per-job subdirectories are deleted after exit. `PI_MAX_JOBS_PER_GUILD` defaults to 3 (1–4), `PI_JOB_TIMEOUT_S` to 1,800 seconds (30 minutes). `TASK_CARD_CHANNEL` defaults to the status channel/thread; an explicit ID is global and must be accessible in the same server, so it blocks tasks in other servers. There is no fallback. Pi starts only after the initial card is posted. If Discord accepts a send but times out before returning its ID, an inert working card may need manual removal. `VAD_AGGRESSIVENESS` accepts 0–3 (default 1).

- `PI_AGENT_DIR` defaults to blank (use Pi’s normal profile). For a dedicated profile, pass an absolute path to an existing private directory outside the repo, owned by the service account (mode 0700, no .env or symlink). Pi receives it via `--agent-dir`; authenticate that profile separately.
- `PI_CLEAN_CONTEXT=1` adds `--no-extensions --no-skills --no-prompt-templates --no-context-files --no-mcp`. Default `0` preserves discovery. Both load the bot’s two Pi tools. This does **not** disable shell tools or hide host files. `/settings` reports only default/custom and on/off, not the path or credentials.

### Voice Controls (on the Status Card)

| Action | `openai-live`, `gemini-live` | `openai`, `gemini` |
| --- | --- | --- |
| **Join / Leave** or **🎙️** | Press **Join**: you are in the call, and only you can read the answer to your click. Press **Leave** to stop. After 15 min without a word from you, you are out. | Add 🎙️ and speak: your words are sent as you talk. **Remove 🎙️** to get the answer. Add it again to interrupt the answer and ask something else. |
| **👂 + say `"Alexa"`** | Add 👂 once to opt in, then say `"Alexa"`. A sound means that the bot hears you now. After 30 s without a word from you, you are out. | Add 👂 once, then say `"Alexa"`: a call you can talk in freely until it has been quiet for 30 s. |

**Good to know:**
- **The shared call** (`openai-live`, `gemini-live`): only the microphones of the people the card lists are sent, mixed into one stream. Everybody in the voice channel hears the answers. The first person opens the connection and the last one closes it. A task question or result can open a separate, short connection. Staying connected can cost money even in silence. The bot reminds you once per call, after 10 minutes without anyone speaking.
- **If the AI connection ends or drops**, everyone stays in the shared call. A sound and the card tell you when the bot is reconnecting and when it hears you again. Only a few seconds of speech fit while you wait. After three failed tries, or if the provider refuses the call, the bot says why it stopped. Press **Join** to start again. If Discord drops, join again once Discord is back.
- **One speaker at a time** (`openai`, `gemini`): hold 🎙️ while you speak. After "Alexa", pauses of up to two seconds are fine. Otherwise anyone can take over with 🎙️ or "Alexa", even during an answer. If you take over before an answer starts, the previous question won't get a separate answer.
- **Forgot to release 🎙️?** After 30 s without speech, the bot releases it for you. If you spoke, it asks your question. Otherwise it tells you it heard nothing and ends the turn. The lit 🎙️ no longer records you. Remove it and add it again to speak.
- If the bot loses part of a 🎙️ question while recording or uploading it, it asks you to repeat it rather than asking the model to answer part of it.
- **If Join, 🎙️, 👂 or `"Alexa"` could not be used**, the bot says why in the channel, but not again for every repeat. Stage channels are refused.
- **Standby costs `$0`:** connections open on demand. The bot sets no limit on how long you can speak. If the provider ends a turn at its limit, start another to continue.

---

## Privacy, Access Control & Safety

- **Opt-in consent (👂):** wake-word listening is off per user until they add 👂. Removing 👂 immediately stops the listening and ends a call that person started or joined with the wake word. Whoever pressed Join or 🎙️ goes on.
- **Agree once per session:** 👂, 🎙️ or Join covers every AI company on the status card and local tasks if enabled. `/set` and `/brain` keep the card and 👂 grants.
- **One shared conversation:** any model may hear earlier words, `/say` messages and task summaries, even after someone withdraws or leaves. History stays in RAM until `/clear` or session end, dropping the oldest lines as it fills.
- **Optional role / user allow-list:** leave `ALLOWED_ROLE_IDS` and `ALLOWED_USER_IDS` empty to allow everyone in the server. Set either to comma-separated Discord IDs to restrict commands and voice interaction — others get a private refusal in the menu, no reply to text commands and one short notice for reactions. You can still remove your reactions and use `/hangup` for yourself.
- **Removing a role** counts from the next command, reaction or button press. It doesn't stop an open mic. Remove the person's 👂 or 🎙️ reaction to stop that input immediately. Join is separate: that person can press Leave or use `/hangup`. `/disconnect` stops everyone immediately. For a new `"Alexa"`, a removed role can take longer to count: the bot learns of it only when Discord next updates that member, for example when they write a message. A refused reaction alone does not.
- **Fail-closed boundaries:** clearing status reactions revokes consent/PTT (Join is no reaction, use Leave); deleting the status message or moving the bot to another voice channel ends the session immediately.

---

## Configuration

Common settings in `.env` (boolean flags accept `1/0`, `true/false`, `yes/no`, `on/off`):

| Variable | Default | Purpose |
| --- | --- | --- |
| `AI_SERVICE_PROVIDER` | `openai-live` | Startup mode (`openai-live`, `gemini-live`, `gemini`, `openai`) |
| `ALLOWED_ROLE_IDS` / `ALLOWED_USER_IDS` | *(empty = open)* | Comma-separated Discord role or user IDs allowed to control/use the bot |
| `LIVE_MODEL` / `LIVE_VOICE` | `gpt-live-1.2` / `marin` | OpenAI Live model, and the voice of both OpenAI modes (`LIVE_SPEECH_EAGERNESS`: `low`/`medium`/`high`) |
| `GEMINI_LIVE_MODEL` / `GEMINI_LIVE_VOICE` | `gemini-live-duplex-1` / `Kore` | Gemini Live model, and the voice of both Gemini modes |
| `SYSTEM_INSTRUCTION` | *(short spoken prompt)* | Extra reply style (set empty `SYSTEM_INSTRUCTION=` to keep just the built-in voice and text rules) |
| `COMMAND_PREFIX` | `/` | Prefix for chat commands |

<details>
<summary><strong>Advanced Configuration (budgets, wake word, privacy)</strong></summary>

See [`.env.example`](.env.example) for the complete annotated list, including:
- **Live budgets & cues:** `LIVE_WINDOW_IDLE_SECONDS=30`, `LIVE_BUTTON_IDLE_SECONDS=900`, `LIVE_READY_CUE=1`, `LIVE_START_TIMEOUT_S=5`, `LIVE_PREROLL_MAX_MS=10000`
- **Wake word:** `WAKE_WORD_MODEL_PATH` (custom openWakeWord `.onnx`, relative to repo root)
- **`openai` and `gemini`:** `OPENAI_REALTIME_MODEL_NAME`, `GEMINI_REALTIME_MODEL_NAME`, `GEMINI_ENABLE_GOOGLE_SEARCH`, `OPENAI_REQUEST_TIMEOUT=10`

</details>

---

## Troubleshooting

- **Exits with status 78:** a setting is wrong or missing, the Discord token was rejected, or **Message Content Intent** is off. The last line says which. The systemd unit does not restart it then.
- **Commands missing from the menu:** check the startup log for registration errors and your **Use Application Commands** permission in that channel.
- **Bot ignores text commands:** check **Message Content Intent** in the Discord Developer Portal, `COMMAND_PREFIX`, and `ALLOWED_ROLE_IDS` / `ALLOWED_USER_IDS`.
- **No sound / `libopus` errors:** install it (`brew install opus` on macOS, `libopus0` on Debian and Ubuntu), or use Docker.
- **"API key is missing" with Gemini only:** set `AI_SERVICE_PROVIDER=gemini-live` (or `gemini`) in `.env` and restart.
- **Reactions do nothing:** verify the bot has `Add Reactions` and `Read Message History` in that channel.
- **After a restart** use `/connect` and the new card. Reactions on an old card do nothing.
- **"Local tasks unavailable":** the log names the setting to check (`PI_COMMAND`, `PI_WORKDIR`, `PI_AGENT_DIR` or `PATH`/`HOME`).

---

## Development

```bash
uv sync
uv run --no-sync ruff check --no-cache .
uv run --no-sync ruff format --check --no-cache .
uv run --no-sync pyright
uv run --no-sync pytest -p no:cacheprovider -q
```

All tests run offline (`tests/conftest.py` disables `.env` loading and treats `ResourceWarning` as an error). For deeper session concurrency fuzzing, run `VCAI_FUZZ_SEEDS=2000 uv run --no-sync pytest -p no:cacheprovider -q tests/test_session_interleaving_fuzz.py` (`VCAI_FUZZ_START` sets the first seed, so long runs can be split).

## Acknowledgments & License

- Built with [OpenAI](https://openai.com/), [Google Gemini](https://ai.google.dev/), [discord.py](https://github.com/Rapptz/discord.py), [discord-ext-voice-recv](https://github.com/imayhaveborkedit/discord-ext-voice-recv), and [openWakeWord](https://github.com/dscripka/openWakeWord).
- **Original source code:** MIT License — see [LICENSE.md](LICENSE.md).
- **Bundled wake-word model:** `assets/wakeword_models/alexa_v0.1.onnx` is redistributed unmodified from openWakeWord under **CC BY-NC-SA 4.0** (**NonCommercial**). **Commercial deployments must replace this wake-word model** (or use push-to-talk only). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for full notices and checksums.
