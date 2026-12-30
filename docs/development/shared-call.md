# Shared call

Start with the [consent and privacy rules](../../AGENTS.md#consent-and-privacy).
See [delegation and cancellation](local-tasks.md#voice-delegation-and-cancellation)
and [task announcements](local-tasks.md#announcements-and-reminders) for the Pi side.

## Membership and wake detection

- A person is in the shared call exactly as long as the ledger holds their "call"
  permit, which "Alexa" binds to 👂 and Join does not.
- Wake scanning is local, on 👂 when present, otherwise the exact call permit. A
  source change replaces the detector, never the mic. Check queue identity, serial
  and packet arrival. The sequence call → 👂 → call can reuse the same permit. A
  call-only hit resets both timers and records evidence. It cannot open a mic.
- Say or sound "joined" only once their voice reaches a connected call. Buttons
  act on the call that exists when pressed. Answers say how it is when sent.
  Everybody leaves for themselves, also without access. Never two connections.

## Opening and replacing a connection

- Without people, only a visit to announce a result or question can connect. It
  sends silence, never retries or renews, and ends by itself unless somebody
  joins.
- On the first open only, retry a definite transient failure once after confirmed
  cleanup with at least one original permit. No retry for an ambiguous create or
  an overdue watchdog. Treat this retry as part of the initial open. It uses
  no reconnect attempts.
- A vendor drop keeps people, history and bounded unsent speech. Only `LiveCall`
  replaces the connection, at most three tries until 30 s of stable service.
  `/clear` forgets history and speech, not the retry count.
- Renew near a known expiry after 3 s of quiet, or just before it if not.
- A provider restart without a deadline is immediate. A Discord outage still ends
  the call. `LiveCall` runs on the event loop only and its callbacks are
  synchronous. `BotState` only says whether the session is connected.

## Provider and task-mode changes

Follow the [task admission rules](../../AGENTS.md#pi-access-and-task-admission)
when switching providers or task modes.

- Stage off-lock, recheck the voice epoch and finish promotion even if cancelled.
  Gate the old connection at once. Give its final transcript a bounded wait before
  disposal. Never open on the new provider before disposal finishes. With healthy
  capture replace only the connection. Keep people, retry budget and history,
  never PCM at a different rate. Otherwise end the call synchronously.

## Typed input and Give to AI

- Give to AI uses the clicker’s `/say` path. Bind before deferring, validate the
  whole text with attribution, never read attachments.
- `/say` requires typed input, access, presence and an active shared call with
  people. It opens nothing. At the write recheck the exact connection,
  conversation and sender's stop token, even without a mic. Queue its answer and
  credit speech then. Withdraw unconfirmed credit without undoing accepted jobs.
- Only a confirmed, still current send enters history in write order and restarts
  that person's timer. Never retry.

## Timers and playback

- No local call duration cap. Per person, pause silence and no-interaction time
  together while disconnected or awaiting / playing answers. Even continuous side
  conversation hits the no-interaction hard limit.
- Only recent real speakers get credit for delegation or 400 ms of audible reply,
  never updates.
- Sound first admission, initial failure and last departure, not repeat wakes.
  Bound silence, unanswered questions and pending delegations. Tell people when
  the vendor ends a turn at its limit. `/hangup` works without access.
- Never reduce or discard playback because someone speaks. Keep the 2 s queue
  limit, long-pause catch-up and explicit vendor interruptions. Log queue
  durations once per connection, including silent ones.

## Model tools

- Tell the `openai-live` front model each backend tool it has
  (`effective_instructions`). It sees no tool list, and history can come from a
  call with other tools.
- Both models can `leave_call` without Pi or access. Consume wakes at audible
  reply start or delegation start (atomic function event for Gemini). Require one
  caller in eight seconds, enough actual voiced packets after their wake, and the
  same call permit and connection at execution. Only the matching live delegation
  may spend that claim, once. Stop before sibling tools.
- All models can `show_text` in the status channel. A pending post survives an
  individual departure while others remain, not the connection ending. Acknowledge
  only after Discord accepts. Keep a scrubbed preview in history. Keep inline web
  sources whole. Never post automatically for voice searches. After 2 s show only
  delegation activity on the card, never a query or tool data.
