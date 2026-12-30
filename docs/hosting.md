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
   commands and replies to task cards need it. For role access turn on **Server Members Intent**
   and set `MEMBERS_INTENT=1` before starting.
4. **OAuth2 → URL Generator:** choose `bot` and `applications.commands`, and the permissions
   View Channels, Send Messages, Add Reactions, Read Message History, Attach Files, Connect
   and Speak. For task threads grant Create Public Threads and Send Messages
   in Threads. Without them the bot replies to the task card instead.
5. Open the URL and invite the bot.

Message menus need no new permissions. Without Attach Files long answers are cut,
Pi can't send files and same-channel message snapshots can't be posted. People
need **Use Application Commands** for slash commands and message menus.

## Models

| `/set` | How you talk | Web search | Pi |
| --- | --- | --- | --- |
| `openai-live` (default) | one shared call | on by default | yes, and it can say results aloud |
| `gemini-live` | one shared call | off | by text, not voice |

The bot starts with OpenAI if configured, otherwise Gemini. `/set` works even before
voice connects and remembers the model and Pi switch separately on each server. Text tasks work with either model. If upgrading from `openai` or `gemini`, choose a shared
model explicitly: who is heard and how the call is billed have changed.

- `openai-live` uses a second model (`LIVE_BACKEND_MODEL`) to search and to write
  in the chat.
- Google Search is off because Google wants its search suggestions shown to whoever asked,
  and the bot doesn't do that yet. `gemini-live` uses an experimental Google API and is
  optimized for English. Google's terms are written for professional use by adults: check
  that they fit yours.

## Access and privacy

- Only the Discord application owner (team owner for a team) has access on a new
  server. From Discord's `/` menu, open `/settings` → **Access** to add trusted people
  or roles. The owner always has access. A typed command gives a summary, not a form.
  Opening voice to everyone keeps the list but turns Pi off; only the owner can manage
  existing work. **Use the list again** restricts access immediately, leaving Pi off.
- Missing members are kept unless explicitly removed. Lists over 25 people are
  preserved but not editable there; use roles for larger groups. Enable Server Members
  Intent in Discord and set `MEMBERS_INTENT=1` before restarting for role access.
- On the first complete Discord login, the bot copies old settings from the environment
  to each server it belongs to. No list becomes owner only. Remove old names listed in
  the log after upgrading; **a new database would import them again**. If you used
  roles, set `MEMBERS_INTENT=1` before removing the old role list.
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
  On restart, the bot tries to mark old cards **Ended** and remove cost reminders.
  A crash or missing Discord permissions can leave stale messages.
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

**Pi off is not a lock.** Once Pi is installed, everyone on the access list can turn it on.

1. Install Pi and log in, as the account that runs the bot. Check that `pi` starts there. For
   the Linux service, also with its `PATH`:
   `sudo -u voicecord -H env PATH=/usr/local/bin:/usr/bin:/bin pi`
2. Use a list in `/settings`, even if it's only you. Do not open voice to everyone.
3. Recommended: in `/settings` → **Pi**, require owner approval. Only the owner can then press **Run**,
   change that round or answer Pi. The rule is fixed when the round is requested.
   Everyone on the list can cancel.
4. Turn it on with `/set` (tasks: Pi on). This survives restarts.
   Turning it off stops new tasks, continuations and changes. Started tasks can still
   ask questions; answer those in Discord.

Good to know:

- Requests, changes, questions, answers, files and results are public in the
  card's channel or its task thread. The bot requests three days of inactivity
  before auto-archive. If it can't reopen or use the thread, check the card.
  Channel boundaries do not isolate tasks: people with access across the server
  can ask the voice AI about them, even after `/clear`.
- Pi gets the request, any supplied messages and attachments, changes and answers,
  not the voice conversation. Attachments aren’t checked for secrets. Approving
  a request allows Pi to download its files, which may have expired by then.
- Voice history stays in RAM only. Non-project task files and Pi's own session (including task
  input) stay on this computer in `PI_WORKDIR/jobs/<id>` for 7 days after last
  use. **Keep** saves them indefinitely. **Stop keeping** starts a fresh 7 days.
  Anyone with access may continue a successful task up to 20 times. Cancelled,
  failed, interrupted and timed-out work is kept for inspection, not continuation.
  A restart interrupts active work; it is never retried automatically.
- `DATA_DIR/bot.db` (default `~/.voicecordai/bot.db`, private SQLite) stores
  access, server settings, task numbers, status, message IDs, retention and short scrubbed result previews,
  not prompts, credentials or voice history. Use local storage and one bot only.
  With Docker, mount persistent volumes for both paths (one for their common
  parent with the defaults). **Stop the bot before copying bot.db and PI_WORKDIR;
  always back up and restore them together**, also when moving computers. Transfer
  `.env` privately. Without the database the bot starts over, including the one-time import.
  An old database
  can miss a later access change or Keep decision. A second process using the same
  database will not start. An unreadable database leaves only owner voice and read-only
  defaults; a busy or invalid jobs directory disables only Pi. Untracked folders from older versions are left alone. Check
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

### Git projects

Only register repositories you trust. **Everybody on any server’s access list
can request work in every registered project.** Names go to the voice model.
Consider requiring owner approval on every server. A worktree separates files,
not permissions: it shares Git objects and refs. Pi runs as you. Its instructions
to commit on the task branch and avoid pushes, merges and branch switches unless
asked are not enforcement.

Use Git with `--no-lazy-fetch`. Set `PI_PROJECTS` as shown in `.env.example` and
restart. Use a normal, complete clone with a commit. The bot account must own
the checkout and Git directories. Keep them separate from `PI_WORKDIR` (neither
inside the other). You can register VoiceCordAI itself. No submodules, partial
or shallow clones, local config includes, custom worktree settings, LFS or
filters. Detection is best effort. Check startup warnings for ignored entries.

The public commit is the starting point, not staged, untracked or ignored files
such as a local `.env`. The bot disables hooks, fsmonitor and global Git config
for its management commands. Pi's own Git can use your hooks, author, signing
and credentials. `--no-approve` doesn't sandbox Pi; unless you set
`PI_CLEAN_CONTEXT=1`, it can read repository and ancestor AGENTS.md / CLAUDE.md.

Look under `PI_WORKDIR/worktrees/<project>/<number>-<id>` for branch
`pi/<number>-<id>`. To see external worktrees in Orca, register the original
repository in Orca, then run
`orca repo set --repo path:/absolute/repo --external-worktree-visibility show`.
Back up the original repository too. If a project check fails, restore the
original registration, checkout and branch, then press **Continue** again.
The bot never recreates them. Missing or mismatched Pi memory still ends continuation.

Project tasks, including failed or interrupted attempts, never expire. To clean
one up yourself, stop the bot and match the project and ID on its card:

1. Check the worktree, including untracked and ignored files, and review commits.
   Save anything you need, including task files and inputs. If creation failed,
   inspect what exists; don't assume a directory belongs to the task.
2. Remove the worktree with Orca or `git -C /absolute/repo worktree remove /absolute/worktree`.
   If Git refuses, investigate. The branch stays available for review.
3. Delete only its `PI_WORKDIR/jobs/<id>` directory, including Pi memory.
   The task record remains in the database.

## When something fails

| What you see | What to do |
| --- | --- |
| It stops at the start (status 78) | Read the last line: a setting is wrong or missing, the token was refused, or Message Content Intent is off. |
| `/connect` asks for `OPENAI_API_KEY`, but you use Gemini | Use `/set gemini-live` before connecting. |
| No commands in the `/` menu | Restart Discord. Then check the bot's log and your Use Application Commands permission. Chat commands still work. |
| Chat commands do nothing | Check Message Content Intent, `COMMAND_PREFIX` and the allowed IDs. |
| Reactions do nothing | Use the newest card; `/connect` links to it. Check Add Reactions and Read Message History. |
| No sound, or an Opus error | Install Opus, or use Docker. |
| The bot speaks but doesn't hear you | Look at the card: are you in the call? Is the bot server-deafened? |
| Pi is unavailable | Check the access list, task channel and host storage. Then look for “Local tasks unavailable” in the log. |
| You didn't hear a result | Look below its card. Nothing is said when nobody who waited is in the voice channel. |
