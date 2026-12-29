# Hosting VoiceCordAI

The [README](../README.md) gets you to a first call. This page has what you need after
that. Every setting is explained in [`.env.example`](../.env.example); restart the bot
after a change.

[Discord](#discord) · [Models](#models) · [Access and privacy](#access-and-privacy) ·
[Running it permanently](#running-it-permanently) · [Pi](#pi) · [When something fails](#when-something-fails)

## Discord

1. Create an application in the [Discord Developer Portal](https://discord.com/developers/applications).
2. **Installation:** set **Install Link** to **None**.
3. **Bot:** press **Reset Token** and save the token as `DISCORD_TOKEN`. Turn **Public Bot**
   off, so that nobody else can invite it. Turn **Message Content Intent** on: chat
   commands and replies to task cards need it. For `ALLOWED_ROLE_IDS`, also turn on
   **Server Members Intent**.
4. **OAuth2 → URL Generator:** choose `bot` and `applications.commands`, and the permissions
   View Channels, Send Messages, Add Reactions, Read Message History, Attach Files, Connect
   and Speak. For task threads grant Create Public Threads and Send Messages
   in Threads. Without them the bot replies to the task card instead.
5. Open the URL and invite the bot.

Without Attach Files long answers are cut and Pi can't send files. People need **Use
Application Commands** for the `/` menu.

To find a user or role ID, turn on Developer Mode in Discord's settings, right-click the
person or role and choose **Copy ID**.

## Models

| `/set` | How you talk | Web search | Pi |
| --- | --- | --- | --- |
| `openai-live` (default) | one shared call | on | yes, and it can say results aloud |
| `gemini-live` | one shared call | off | by text, not voice |

`AI_SERVICE_PROVIDER` chooses the one to start with. You can switch to every model whose
API key is set. Text tasks work with either model. If upgrading from `openai` or `gemini`, choose a shared
model explicitly: who is heard and how the call is billed have changed.

- `openai-live` uses a second model (`LIVE_BACKEND_MODEL`) to search and to write
  in the chat.
- Google Search is off because Google wants its search suggestions shown to whoever asked,
  and the bot doesn't do that yet. `gemini-live` uses an experimental Google API and is
  optimized for English. Google's terms are written for professional use by adults: check
  that they fit yours.

## Access and privacy

- **Who may use it:** `ALLOWED_USER_IDS` and `ALLOWED_ROLE_IDS`. If both are empty, everyone
  in the server may. Pi needs at least one of them.
- **Taking access away** removes that person from the AI call as soon as the bot
  receives the change. 👂 keeps listening locally but can't rejoin without access.
  Started tasks continue. Prompts, changes and answers need access when sent.
  If Discord disconnects or the server is unavailable, they wait up to 60 seconds
  for a fresh membership check, within the usual time limits.
- **Memory:** one conversation per session, only in the bot's memory. When it is full the
  oldest lines go. Pi's questions and short results are part of it. What the AI companies
  keep is up to their terms; the bot asks for no stored sessions where they offer the choice.
- **The card is the control.** Deleting it, or moving the bot to another voice channel, ends
  the session at once. Clearing reactions withdraws 👂 but does not undo **Join**.
- **Logs** hold no conversations and no keys, unless you set `LOG_THIRD_PARTY_DEBUG=1`: use
  that only for short, private debugging.

## Running it permanently

**Linux service.** Adjust the account and paths in
[`deploy/voicecordai.service`](../deploy/voicecordai.service) and set `LOG_FILE=` in `.env`,
because systemd keeps the output itself. Then:

```sh
sudo cp deploy/voicecordai.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now voicecordai
journalctl -u voicecordai -f
```

**Update**, as the account that owns the folder:

```sh
git pull && uv sync --locked --no-dev && sudo systemctl restart voicecordai
```

**Docker** needs neither uv nor Opus on the host. The image doesn't include Pi.

```sh
docker build -t voicecordai .
docker run --env-file .env voicecordai
```

## Pi

[Pi](https://github.com/earendil-works/pi) is a coding agent. The bot starts it for each
task, posts what it does on a card, and lets people change or stop the task.

**Pi can do whatever its account on that computer can do. It is not in a sandbox**, and
anybody's words in the call can influence a task. Give it an account of its own on a
computer without anything you couldn't lose, and allow only people you trust. Its models
may run at another company.

**`DELEGATION_MODE=cloud` is only how the bot starts, not a lock.** Once Pi is installed and
somebody is on the access list, everyone on it can turn Pi on.

1. Install Pi and log in, as the account that runs the bot. Check that `pi` starts there. For
   the Linux service, also with its `PATH`:
   `sudo -u voicecord -H env PATH=/usr/local/bin:/usr/bin:/bin pi`
2. Set `ALLOWED_USER_IDS` or `ALLOWED_ROLE_IDS`.
3. Recommended: `TASK_APPROVAL=owner`. Then nothing runs until the owner of the Discord
   application (or of its team) presses **Run**, also for each follow-up. Only the owner
   can change a running task or answer Pi, and must be on the access list for that.
   Everyone on the list can cancel.
4. Turn it on with `/set` (tasks: Pi on), or for every start with `DELEGATION_MODE=local`.
   Turning it off stops new tasks, continuations and changes. Started tasks can still
   ask questions; answer those in Discord.

Good to know:

- Requests, changes, questions, answers, files and results are public in the
  card's channel or its task thread. The bot requests three days of inactivity
  before auto-archive. If it can't reopen or use the thread, check the card.
  Channel boundaries do not isolate tasks: people with access across the server
  can ask the voice AI about them, even after `/clear`.
- Pi gets the request, the changes and the answers, not the conversation. Files it sends are
  not checked for secrets.
- Voice history stays in RAM only. Task files and Pi's own session (including task
  input) stay on this computer in `PI_WORKDIR/jobs/<id>` for 7 days after last
  use. **Keep** saves them indefinitely. **Stop keeping** starts a fresh 7 days.
  Anyone with access may continue a successful task up to 20 times. Cancelled,
  failed, interrupted and timed-out work is kept for inspection, not continuation.
  A restart interrupts active work; it is never retried automatically.
- `DATA_DIR/bot.db` (default `~/.voicecordai/bot.db`, private SQLite) stores
  task numbers, status, message IDs, retention and short scrubbed result previews,
  not prompts, credentials or voice history. Use local storage and one bot only.
  With Docker, mount persistent volumes for both paths (one for their common
  parent with the defaults). **Stop the bot before copying bot.db and PI_WORKDIR;
  always back up and restore them together.** An old database can miss a later
  Keep decision. Untracked folders from older versions are left alone. Check
  disk usage yourself; above 10 GB the bot warns in `/settings` and the log.
- The bot checks for expiry hourly. It uses the latest of the task timestamp,
  folder modification time and Pi session file modification time. Cleanup can
  be late: it skips uncertain ownership, busy folders and clock jumps. After
  a gap of over a day, allow a day of uptime and at most one deletion per hour
  until caught up. Don't put other data or mounts inside `jobs/`.
- Leaving voice, changing models, a Discord reconnect and `/clear` do not stop
  tasks. Stopping a task cannot undo actions or stop programs Pi left running.
- On `openai-live` the bot says questions and results to those who joined, even if the call has
  ended by then. It connects briefly for that, at your cost and without anybody's microphone.
  Everyone in the channel can hear it. **Leave** or `/hangup` opts only you out.
- `PI_AGENT_DIR` gives Pi a profile of its own, `PI_CLEAN_CONTEXT=1` starts it without your
  extensions and skills. Neither is a sandbox.

## When something fails

| What you see | What to do |
| --- | --- |
| It stops at the start (status 78) | Read the last line: a setting is wrong or missing, the token was refused, or Message Content Intent is off. |
| `/connect` asks for `OPENAI_API_KEY`, but you use Gemini | Set `AI_SERVICE_PROVIDER=gemini-live`. |
| No commands in the `/` menu | Restart Discord. Then check the bot's log and your Use Application Commands permission. Chat commands still work. |
| Chat commands do nothing | Check Message Content Intent, `COMMAND_PREFIX` and the allowed IDs. |
| Reactions do nothing | Use the newest card; `/connect` links to it. Check Add Reactions and Read Message History. |
| No sound, or an Opus error | Install Opus, or use Docker. |
| The bot speaks but doesn't hear you | Look at the card: are you in the call? Is the bot server-deafened? |
| Pi is unavailable | Check the access list and `TASK_CARD_CHANNEL`. With `TASK_APPROVAL=owner` the bot must know its owner. Then look for “Local tasks unavailable” in the log. |
| You didn't hear a result | Look below its card. Nothing is said when nobody who waited is in the voice channel. |
