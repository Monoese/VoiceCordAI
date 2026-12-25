# AGENTS.md

VoiceCordAI is a Python 3.13 Discord voice bot managed with `uv`. OpenAI and
Gemini each offer Turn (record a request, send it, play the reply) and Live
(full duplex, one caller at a time). `/set <provider>` switches at runtime.
Commands use the configurable `COMMAND_PREFIX` (default `/`), not Discord slash
commands. Live calls can delegate background tasks to the cloud or a local Pi.

## Where things live

- `src/core/`: shared domain types. `ConsentRegistry` is the single consent
  ledger; also `AccessPolicy`, task and tool-policy types.
- `src/config/`: the only place that reads the environment.
- `src/audio/`: capture, wake word, playback. `dave_adapter.py` is the only seam
  over the voice-receive and DAVE libraries.
- `src/ai_services/`: provider managers. `registry.py` (`ProviderSpec`) defines
  provider identity and capabilities; `harness/pi_rpc.py` supervises Pi.
- `src/bot/session/`: `GuildSession` routes events, owns the action lock and fans
  out revocation. Put behavior in a collaborator: `TurnController`,
  `LiveModeController` (+ `live_window.py`, `live_policy.py`), `ProviderSwitcher`, `SessionNotices`,
  `TaskGateway` / `TaskCards`, `LinkRecovery`, `SessionFence` (fail closed).

## Consent and privacy

1. **Consent.** Unconsented audio must never leave the process. On withdrawal,
   synchronously fence affected capture and publication and wipe affected memory
   (including shared history) before any await (`gate_close_sync` for Live).
   Never gate withdrawal on access. PTT release is not withdrawal: Turn may
   submit the recording; Live closes the window and keeps history.
2. **Logging.** Never log credentials, user content, provider error messages or
   exception text. For unexpected exceptions use only
   `src.utils.safe_log.log_unexpected(..., exc=exc)`. Report exception types and
   places, not values.

- Record a reaction in the ledger before the first await. A change that waits for a
  lock is invisible to withdrawal and to the re-read. A reply carries the people
  whose words it may use, because history can be gone before playback ends.
- Authorize audio by packet arrival, not callback time. After any await, reject
  stale results: the same user may have a new grant, session or provider.
- The gateway (reactions, commands) and the voice link fail separately. After 5 s
  without the gateway, `LinkRecovery` suspends capture, wake audio included, until
  the card's reactions are re-read; only revoke entries older than that read. READY
  replaces the guild objects, so it ends the session. A join event precedes the
  voice handshake.
- Turn ends only through `_finish_recording_locked`. Keep `TurnSubmission` frozen
  and recheck its epochs and grant before upload.
- Live: keep `LiveWindowPolicy` pure. Only `_push` calls `session.push`, under
  `publication_lock` with the exact grant. Take that lock before the policy lock.
- A vendor or disclosure change resets consent, history and the status card,
  even between two Turn providers. Stage the candidate off-lock, revalidate
  epochs before promotion, and finish a committed handoff even if `/set` is
  cancelled.

## Local tasks

- A job can outlive its call. PTT release, hangup, idle close or handoff ends
  voice delivery, not the job; only the original call may hear results. Recheck
  access before execution and each publication. Cards are channel-visible.
- Only a task whose prompt never reached Pi may invite a retry. A later failure may
  already have acted.
- Withdrawal, the requester leaving voice, voice loss or session end cancels
  affected jobs synchronously, even after hangup. Only the owner may `/cancel`,
  even after losing access. Local tasks require `ALLOWED_USER_IDS`; roles never
  grant local execution.
- Pi runs with host privileges, not in a sandbox. Keep its environment
  allowlisted and free of bot credentials. Never log task content or raw RPC.
- `TaskGateway` owns long jobs, settle timers and Pi reapers. Join them with
  `gateway.wait_settled()`, or shielded `aclose()` on shutdown. Only bounded
  deliveries and deletes go in `track_control`.

## Engineering boundaries

- No network I/O under `GuildSession._action_lock`. `*_locked` methods require
  the caller to hold it and assert so on entry. Own and shield cleanup tasks.
- Keep `VoiceIngress.write()` and `PcmOutputSource.read()` O(1) and lock-light:
  no I/O, resampling or model loads. Load ONNX wake-word models off the event loop.
- Import only from your layer or below: exceptions/core/config/utils → audio →
  ai_services → bot. `core` and `config` import only themselves and exceptions.
  Build provider settings at manager creation, not at import.
- Use declared interfaces and `ProviderSpec` capabilities: no `getattr` probes on
  `src/` types and no provider-name branches outside `ai_services` and `config`.
- Legacy Turn audio (`sinks.py`, `playback.py`, `processing.py`) is bug-fix only.
  Verify DAVE and Linux ONNX before changing pinned voice or wake-word dependencies.

## Verification and delivery

- Tests stay offline: loopback fakes, `monkeypatch` for `Config`, shared builders
  in `tests/support/`. Prefer public collaborators (`session.live.runtime`); the
  invariant, ingress-consent and fuzz suites reach internals only via `probe.py`.
- Settle session work with `session.wait_quiescent()`. It skips the recording
  timer and turn-phase watcher; keep other long-lived pollers out of
  `TaskRegistry.background`.
- For consent or lifecycle changes, test the race (e.g. revoke then re-grant
  while work is pending), not just the end state. Raise `VCAI_FUZZ_SEEDS` for
  deeper interleavings.
- `tests/architecture/` holds ratchets: lower a limit when its metric shrinks,
  never raise one to pass.

```sh
uv run --no-sync ruff check --no-cache .
uv run --no-sync ruff format --check --no-cache .
uv run --no-sync pyright
uv run --no-sync pytest -p no:cacheprovider -q
uv lock --check
PYTHON_DOTENV_DISABLED=1 PYTHONDONTWRITEBYTECODE=1 DISCORD_TOKEN=test uv run --no-sync python -c "import main"
```

Develop and verify on `dev`. Merge to `main` only after local checks and CI
(`test`, `docker`) pass. Never commit `.env`, logs or scratch files.
