# AGENTS.md

VoiceCordAI is a Python 3.13 Discord voice bot managed with `uv`. OpenAI and
Gemini share one streaming pipeline. `openai-live` and `gemini-live` hold one call
that everybody shares, mixed into one stream. Only `openai-live` can delegate to Pi by voice.
Switch and save per server with `/set [model] [tasks]` (text: `/set local` or `/set cloud` for tasks).
The same commands and access checks serve Discord's `/` menu and text messages
(`COMMAND_PREFIX`, default `/`). Only the hidden text alias `brain` is extra.
Register once at login. Menu set, clear and disconnect are public from defer on;
access refusals, other menu commands and buttons are private. Expire only bot
receipts, mistakes and transient notices after 60s; keep work and session endings. Replace the cost reminder every 15
minutes of connected time with people, and delete it on last exit. Track cards and
cost reminders by message ID; session/past_cards.py retires only verified pre-start
messages from this bot, best effort.

## Where things live

- `src/core/`: shared domain types including `ConsentRegistry` (sole consent
  ledger), `AccessPolicy`, task types.
- Only `src/config/` reads the environment. GuildSettings in core/preferences.py
  declares all Discord settings; bot/settings.py owns validation, import and publication.
  Import once on first full READY in the same transaction as its marker. One writer
  per guild, compare only edited fields, join writes through publication.
  bot/settings_ui.py: text summary, private menu. Bind every action to guild,
  opener and current access. Check raw select IDs, not partial resolved values.
  REST membership is for display only. Public notices name fields, never lists.
  Freeze timers/cues on admission or wake, approval per round. Refresh approval
  through ProviderSwitcher. Apply now also binds the saved snapshot and session.
  Never start a second process on a busy database. Read failure: owner voice only, Pi off.
- `src/audio/`: capture, wake word, playback. Keep inbound DAVE decryption and
  patches to `voice_recv` internals in `dave_adapter.py`.
- `src/ai_services/`: provider managers. `registry.py` (`ProviderSpec`) defines
  provider identity and loads a vendor's SDK only when it is usable;
  `providers/window_provider.py` holds how all of them open and shut down;
  `harness/pi_rpc.py` supervises Pi, `pi_workspace.py` its files.
- `src/bot/session/`: `GuildSession` routes events, owns the action lock and fans
  out revocation. Put behavior in a collaborator: `LiveModeController` owns the
  capture. `CallDesk` + `LiveCall` run the call (`call_desk.py`, `live_call.py`,
  `call_roster.py`, `call_settings.py`). Also `ProviderSwitcher`, `SessionNotices`,
  `Announcements` (pending lines and audiences),
  `LinkRecovery`, `SessionFence` (fail closed).
- `src/bot/tasks/`: one `TaskBoard` per guild owned by `VoiceCog`, with
  `BoardCard`, `TaskSleep` and `TaskAccess`. A voice session is an optional listener.

## Rules for every input

1. Decide and record in the callback, before its first await. No queue.
2. A stop acts at once and voids earlier starts, also an "Alexa" still being
   recognized: one person's, or everybody's if it is global.
3. After an await or another thread, check by token, epoch or serial that this
   operation is still valid, not that the state looks right.
4. The state decides what is sent, shown and sounded. No second copy.

`tests/support/inputs.py` lists the inputs and whom each stops. Add new ones, also a
new branch of a listener.

## Consent and privacy

1. **Consent.** Unconsented audio must never leave the process. On withdrawal,
   synchronously fence the capture and publication of that exact grant before any
   await (`gate_close_sync` for Live). Never gate withdrawal on access. It ends the
   listening, not what was said before. Removing 👂 leaves Join alone.
2. **Logging.** Never log credentials, user content, provider error messages or
   exception text. For unexpected exceptions use only
   `src.utils.safe_log.log_unexpected(..., exc=exc)`. Report exception types and
   places, not values.

- A session has one `Conversation`, shared by everybody and every model, in RAM only
  and bounded. One agreement (👂 or Join) covers the session, all configured
  companies and local tasks. Tell people this on the card. Withdrawal stops
  listening; it never filters earlier words or task summaries out of history.
  Request no session storage from both. Refuse an explicit OpenAI storage
  contradiction; an omitted flag or Gemini's response doesn't verify storage.
  `/clear` ends the call and drops whatever was said for the next one;
  tasks go on. A shared call keeps its people and reconnects. A forgotten
  conversation ignores late writes.
- Authorize audio by packet arrival, not callback time.
- Empty list = owner only. Open voice keeps but ignores the list, disables Pi and
  requires confirmation. Reusing the list leaves Pi off. Only the application or team
  owner can manage remaining work. Role lists require Members intent. Recheck access from the current guild
  cache, never the original message. On loss stop just that caller, not
  their ear. Clear mixed speech and /say credit, including in-flight
  delegations. Recheck participants (including typists) at each Pi write;
  restored access counts.
- The gateway (reactions, commands) and voice link fail independently. After 5 s
  without the gateway, `LinkRecovery` suspends capture, including wake audio, until
  the card's reactions are re-read. Revoke only entries older than that read.
  READY replaces guild objects, ending the session. A join event precedes the
  voice handshake.
- Shared call: a person is in it exactly as long as the ledger holds their "call"
  permit, which "Alexa" binds to 👂 and Join does not.
  Wake scanning is local, on 👂 when present, otherwise the exact call permit.
  A source change replaces the detector, never the mic. Check queue identity,
  serial and packet arrival: call → 👂 → call can reuse the same permit.
  A call-only hit resets both timers and records evidence; it cannot open a mic.
  Say or sound "joined" only once their voice reaches a connected call.
  Buttons act on the call that exists when pressed. Answers say how it is when
  sent. Everybody leaves for themselves, also without access. Never two connections.
  Without people, only a visit to announce a result or question can connect. It sends silence,
  never retries or renews, and ends by itself unless somebody joins.
  On the first open only, retry a definite transient failure once after
  confirmed cleanup with at least one original permit. No retry for an
  ambiguous create or an overdue watchdog. This is not a reconnect.
  A vendor drop keeps people, history and bounded unsent speech. Only `LiveCall` replaces the connection, at most three tries until
  30 s of stable service. `/clear` forgets history and speech, not the retry
  count. Renew near a known expiry after 3 s of quiet, or just before it if not.
  A provider restart without a deadline is immediate. A Discord outage still
  ends the call. `LiveCall` runs on the event loop only and its callbacks are
  synchronous. `BotState` only says whether the session is connected.
- Give to AI uses the clicker’s `/say` path. Bind before deferring, validate
  the whole text with attribution, never read attachments.
- `/say` requires typed input, access, presence and an active shared call
  with people. It opens nothing. At the write recheck the exact connection, conversation
  and sender's stop token, even without a mic. Queue its answer and credit
  speech then; withdraw unconfirmed credit without undoing accepted jobs.
  Only a confirmed, still current send enters history in write order and
  restarts that person's timer. Never retry.
- No local call duration cap. Per person, pause silence and no-interaction time
  together while disconnected or awaiting / playing answers. Even continuous
  side conversation hits the no-interaction hard limit. Only recent real
  speakers get credit for delegation or 400 ms of audible reply, never updates.
  Sound first admission, initial failure and last departure, not repeat wakes.
  Bound silence, unanswered questions and pending
  delegations; tell people when the vendor ends a turn at its limit.
  `/hangup` works without access.
- Never reduce or discard playback because someone speaks. Keep the 2 s
  queue limit, long-pause catch-up and explicit vendor interruptions.
  Log queue durations once per connection, including silent ones.
- Only `LiveCall._send` pushes audio. Check exact grants under `publication_lock`.
- Keep the same card and 👂 grants across provider and task-mode changes.
  Stage off-lock, recheck the voice epoch and finish promotion even if cancelled.
  Gate the old connection at once. Give its final transcript a bounded wait
  before disposal; never open on the new provider before disposal finishes.
  With healthy capture replace only the connection. Keep people, retry budget
  and history, never PCM at a different rate. Otherwise end the call synchronously.
- Both models can `leave_call` without Pi or access. Consume wakes at audible
  reply start or delegation start (atomic function event for Gemini). Require
  one caller in eight seconds, enough actual voiced packets after their wake,
  and the same call permit and connection at execution. Only the matching
  live delegation may spend that claim, once. Stop before sibling tools.
- All models can `show_text` in the status channel. A pending post survives an
  individual departure while others remain, not the connection ending.
  Acknowledge only after Discord accepts; keep a scrubbed preview in history.
  Keep inline web sources whole; never post automatically for voice searches.
  After 2 s show only delegation activity on the card, never a query or tool data.

## Local tasks

- Local mode enables text tasks on every model. `ProviderSpec.local_tasks`
  means voice support; only a connection with Pi tools may use them.
  Only explicit tasks settings change admission. Cloud closes immediately; local
  commits after preflight, storage and a final request and access check. Discard stale provider candidates. Failed voice
  updates do not roll back text. Bind tools and mirrors to link and admission.
  Off invalidates unopened prompts, changes and Continue forms, not started
  tasks or public answers to their questions.
- `/task` goes straight to the board in local mode, even outside voice.
  Name the author on the card, not in the request. Recheck access at the write.
  Create a public thread on the verified card when possible. Use it for notes,
  questions, files and results. Reopen archives; on definite failure reply to
  the original card. Ping only the typed requester on completion and questions
  (owner instead for questions in owner mode). Never guess a speaker.
  Unconfirmed result: edit the
  card without mentions. Never resend a possibly delivered reply. Carry
  result truncation through every fallback; keep only a bounded summary
  for the model and sleepers.
- Answer tools immediately. Shared `CallTurns`
  checks fresh speech once per delegation since last acceptance, even without
  a pause. Playback starts settle answers in order; a refusal drops only its own.
  When speech overlaps commentary, allow for the speaker’s own answer first.
- Tell the `openai-live` front model each backend tool it has (`effective_instructions`):
  it sees no tool list, and history can come from a call with other tools.
  Mirror verified text actions silently to that local call only, never as speech.
- Require list mode. Freeze approval per round. Pi runs unsandboxed with host privileges. Send
  only the posted request, its materials, changes and answers, after any required owner approval.
  Allowlist the environment; never log task content, bot credentials or raw RPC.
- `tell_task` needs the same speech and access as `run_task`. `read_task` needs
  access, not speech. Only posted, approved tasks on this server are visible:
  active, continuable and the last 20 finished. Clear keeps accepted changes. People may still use `/tell` or reply to a task card or change note.
  Recheck their access at the write. In owner mode changes must be typed by the owner.
- Persistent records go only through `src/storage/`, off-loop, one private SQLite
  database per bot. Lock jobs/ separately. Persist posting and the guild counter
  together, running before prompt, stable outcome before results. Never replay.
  Keep a pending attempt separate from the last stable round. Store scrubbed
  previews, never raw input or voice history. Dynamic task buttons check guild,
  message, job, attempt and question. Keep lasts indefinitely; Stop keeping resets
  the 7 days after use. Failures retain files, not continuation rights.
- PI_PROJECTS is host-only. Parse a leading #name on new typed requests only,
  never materials or follow-ups. Voice uses a per-connection enum. Freeze and
  display the project and base before approval. Serialize management Git by
  common directory. Persist intent before add and verified identity before Pi.
  Never delete project records, worktrees or branches, even partial ones.
  Recheck registration, linked checkout, branch and session cwd before reuse.
  A failed Git check blocks this attempt, not future retries. Preserve the
  sleeper and Continue button on a certain non-send unless Pi memory is lost.
  Only cwd moves; inputs, session and public work/ stay in jobs/<id>.
- Only Expiry deletes ordinary jobs: hold the reservation and directory lease; require an
  expired, idle, unkept SQLite record still identical at commit. Mark deleting
  before unlinking beneath the jobs fd; resume only the same physical tree.
  Never follow links, guess at orphaned files or delete through a clock jump.
- A round is a Job. Only a complete, reaped round can sleep. Keep its unlocked
  workspace (send only from `work/`, never `session/`), not a process or slot.
  On wake verify the original session file and Pi's state before the prompt.
  A follow-up reserves synchronously, reuses the original card and thread,
  and gets fresh approval and limits. Verify the new request in public before
  editing the card; Run must show that exact request. Use unique attempt IDs
  and bind question actions to their message. Finish the final card edit
  before allowing another round. Restore the sleeper only on a certain non-send, never
  with lost memory. Only board close fences sleepers and unstarted follow-ups;
  join all deletions. Voice teardown never closes the board.
- Bind `tell_task` to round, running or asleep, and question at delegation.
  Refuse for 3 s from settlement, measured at input.
  Only `tell_task`, `/tell`, **Continue** and a leading bot mention in the
  task thread may wake. Reject nested `/task`. Route commands, then exact
  replies, then leading mentions. Never fall through from a task thread or a
  handled reply to a new task. Elsewhere a mention may include a resolved
  same-channel reply. Plain chat never reaches Pi.
  Reject older messages on state changes and bound recent IDs.
  Retire only this task’s pending result. Keep its history.
- Give to Pi binds the opener, guild, channel, board and Pi admission at click.
  Only the clicker or mention writer delegates, never the quoted author.
  Treat messages and files as data. Freeze text, verify public requests,
  attach message.txt only locally. Download only for approved new rounds
  into inputs/<attempt>/ under lease before running. Discard unsent batches.
  Never expose download URLs or input paths on the card.
- Serialize up to ten changes per round. Verify each public note before steering
  Pi once. Only an exact user echo and a matching queued reply mean "read".
- Pi's two tools use RPC input dialogs. Never await replies or handlers in the
  reader. `/tell` and card replies answer the job’s one open question. Modal,
  Skip, numbered choices and question replies target exactly that question.
  Validate choices at RPC and before display; submit the public choice text.
  Run discord_ask sequentially. Pause only for verified public waits (30 min
  each); never extend the budget for posting or overrun.
  A thread input is its own public record: take its original text, not edits.
  React ✅ only for a confirmed change; a written answer is sent, not read.
  Otherwise verify a public note before answering, independently of changes.
  Only registered commands win over replies. Reject a leading slash command
  on new prompts (including follow-ups), not on prefixed changes or answers.
  Use the result ticket for the question; retire its line when it closes.
  Send only bounded regular files opened by name relative to the job descriptor,
  without following links. Join all reads and dialogs before releasing the lease.
- Bind `task_result_sink()` for each unsettled round at admission, voice attach
  and clear. Never replay earlier events. Only verified cards get acceptance
  notes and request labels on scrubbed first paragraphs. Keep up to eight
  lines for 120 s. Join or the wake word adds a listener; silence and lost links
  do not remove them. Leave, `/hangup` or losing the exact ear a listener depends
  on opts them out. Drop pending lines on clear, move or detach; only clear
  preserves the audience for future events.
  Only `openai-live` can announce after gateway verification. Send each line
  once. For an unanswered question only, build a new connection-only reminder
  on a new permit’s first connection. At most three writes total, 60 s apart;
  cue at the write, no extra history or visits. Let the model
  pick a pause. Never send over a pending or playing answer. For a minute,
  refusing a repeat from the model
  also gives that line, only to the same conversation, unless the task changed.
- Voice cancel needs a single write, unspent speech and the exact active round
  and question at delegation, at least 3 s after admission or question closure.
  It never wakes a sleeper. With access, cancel until Pi settles. Jobs outlive calls, withdrawal, lost
  links and model or mode changes. Never retry work Pi may have received.
- Disconnect and guild unavailability gate human input to Pi. Wait up to 60s
  before a write for RESUMED, complete READY or guild availability; recheck
  permissions from bot.get_guild without yielding before writing. Fence boards
  on removal, absence at READY or unload; own and join `board.aclose()`.
  Use `board.wait_settled()` in tests, not the session's short-work queue.

## Engineering boundaries

- No network I/O under `GuildSession._action_lock`. In `src/bot/session/`,
  `*_locked` methods require the caller to hold it and assert so on entry. Own and
  shield cleanup tasks.
- Keep `VoiceIngress.write()` and `PcmOutputSource.read()` O(1) and lock-light:
  no I/O, resampling or model loads. Load ONNX wake-word models off the event loop.
- Import only from your layer or below: exceptions/core/config/utils → audio/storage →
  ai_services → bot. `core` and `config` import only themselves and exceptions.
  Build provider settings at manager creation, not at import.
- Use declared interfaces and `ProviderSpec` capabilities: no `getattr` probes on
  `src/` types and no provider-name branches outside `ai_services` and `config`.
- Verify DAVE and Linux ONNX before changing pinned voice or wake-word dependencies.

## Verification and delivery

- Tests stay offline: loopback fakes, `monkeypatch` for `Config`, shared builders
  in `tests/support/`. Prefer public collaborators (`session.live.runtime`); the
  invariant, ingress-consent and fuzz suites reach internals only via `probe.py`.
- Test behavior required of all models in `tests/test_every_model.py`, which opens
  each model both ways and covers Discord packets through playback. What several
  people do in a shared session goes to `tests/test_call_desk.py`.
- Settle session work with `session.wait_quiescent()`. Keep long-lived pollers out
  of `TaskRegistry.background`.
- For consent or lifecycle changes, test the race (e.g. revoke then re-grant
  while work is pending), not just the end state. Raise `VCAI_FUZZ_SEEDS`
  for deeper interleavings; `VCAI_FUZZ_START` splits session-interleaving
  and shared-session runs into parallel parts.
- In `tests/architecture/`, lower the private-access and `getattr` limits when
  their counts shrink. Never raise them to pass.
- Each fact has one place: README (what it is, first call), `docs/hosting.md`
  (hosting), `.env.example` (every setting), `/help` and the card (use), this file
  (development). Change it there, in the same commit. Keep README under 100 lines.

```sh
uv sync  # Once, with the development tools.
uv run --no-sync ruff check --no-cache .
uv run --no-sync ruff format --check --no-cache .
uv run --no-sync pyright
uv run --no-sync pytest -p no:cacheprovider -q -n auto --dist worksteal
uv lock --check
PYTHON_DOTENV_DISABLED=1 PYTHONDONTWRITEBYTECODE=1 DISCORD_TOKEN=test uv run --no-sync python -c "import main"
```

Develop and verify on `dev`. Merge to `main` only after local checks and CI
(`test`, `docker`) pass. Never commit `.env`, logs or scratch files.
