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

## Development guides

Read the guides for the affected files and behaviors before editing.

| Read | Files and behavior |
| --- | --- |
| [Shared call](docs/development/shared-call.md) | `src/audio/`, `src/bot/session/`, `src/ai_services/providers/`, wake words, playback, reconnects, `/say`, Give to AI |
| [Local tasks](docs/development/local-tasks.md) | `src/bot/tasks/`, `src/ai_services/harness/`, `src/storage/`, Pi worktrees, `/task`, `/tell`, Continue, Give to Pi |
| Both guides | `src/ai_services/local_tools.py`, `/set`, `/settings`, `/clear`, `/hangup`, access changes, gateway or guild outages and recovery, provider switching, voice delegation, task announcements and voice cancellation |

For `voice_cog.py`, follow the command, button or event to the relevant guides.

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
- Only `LiveCall._send` pushes audio. Check exact grants under `publication_lock`.
- Keep the same card and 👂 grants across provider and task-mode changes.

## Pi access and task admission

- Local mode enables text tasks on every model. `ProviderSpec.local_tasks` means
  voice support. Only a connection with Pi tools may use them. Only explicit task
  settings change admission. Failed voice updates do not roll back text.
- Require list mode. Freeze approval per round. Pi runs unsandboxed with host
  privileges. Send only the posted request, its materials, changes and answers,
  after any required owner approval. Allowlist the environment. Never log task
  content, bot credentials or raw RPC.
- Never retry work Pi may have received.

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
- Keep each fact in one place. README covers the project and first call, `docs/hosting.md`
  covers hosting, `.env.example` lists settings, and `/help` and the card explain use.
  Keep shared development rules here and details in the relevant guide. Update
  the owning document in the same commit. Keep README under 100 lines.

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

Write commit titles in English, starting with a capital, in at most 72 characters.
The body says why, what changed and what it affects, for a reader who knows nothing
about the plan. Leave out phases, task codes and review rounds. One topic per commit.
Commit each step once it is accepted, so that a large change is never one commit.
