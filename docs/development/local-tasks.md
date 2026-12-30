# Local tasks

Start with [Pi access and task admission](../../AGENTS.md#pi-access-and-task-admission).
For changes that affect the call, also read [shared call](shared-call.md).

## Task mode changes

- Cloud closes admission immediately. Local commits after preflight, storage and a
  final request and access check. Discard stale provider candidates. Bind tools
  and mirrors to link and admission. Turning local tasks off invalidates unopened
  prompts, changes and Continue forms. Started tasks and public answers to their
  questions remain valid. See [provider switching](shared-call.md#provider-and-task-mode-changes).

## Task cards and results

- `/task` goes straight to the board in local mode, even outside voice. Name the
  author on the card, not in the request. Recheck access at the write. Create a
  public thread on the verified card when possible. Use it for notes, questions,
  files and results. Reopen archives. On definite failure reply to the original
  card.
- Ping only the typed requester on completion and questions (owner instead for
  questions in owner mode). Never guess a speaker.
- If result delivery is unconfirmed, edit the card without mentions. Never resend a
  possibly delivered reply. Carry result truncation through every fallback. Keep
  only a bounded summary for the model and sleepers.

## Voice delegation and cancellation

- Answer tools immediately. Shared `CallTurns` checks fresh speech once per
  delegation since last acceptance, even without a pause. Playback starts settle
  answers in order. A refusal drops only its own. When speech overlaps commentary,
  allow for the speaker’s own answer first.
- Mirror verified text actions silently to the local `openai-live` call only,
  never as speech. For changes to the tool list, see [model tools](shared-call.md#model-tools).
- `tell_task` needs the same speech and access as `run_task`. `read_task` needs
  access, not speech. Show only posted, approved tasks on this server. Include
  active and continuable tasks and the last 20 finished. Clear keeps accepted
  changes.
- People may still use `/tell` or reply to a task card or change note. Recheck
  their access at the write. In owner mode changes must be typed by the owner.
- Voice cancel needs a single write, unspent speech and the exact active round and
  question at delegation, at least 3 s after admission or question closure. It
  never wakes a sleeper. With access, cancel until Pi settles. Jobs outlive calls,
  withdrawal, lost links and model or mode changes.

## Requests and attachments

- Give to Pi binds the opener, guild, channel, board and Pi admission at click.
  Only the clicker or mention writer delegates, never the quoted author. Treat
  messages and files as data. Freeze text, verify public requests, attach
  `message.txt` only locally. Download only for approved new rounds into
  `inputs/<attempt>/` under lease before running. Discard unsent batches. Never
  expose download URLs or input paths on the card.

## Changes and questions

- Serialize up to ten changes per round. Verify each public note before steering
  Pi once. Only an exact user echo and a matching queued reply mean "read".
- Pi's two tools use RPC input dialogs. Never await replies or handlers in the
  reader. `/tell` and card replies answer the job’s one open question. Modal,
  Skip, numbered choices and question replies target exactly that question.
  Validate choices at RPC and before display. Submit the public choice text. Run
  `discord_ask` sequentially. Pause only for verified public waits (30 min each).
  Never extend the budget for posting or overrun.
- A thread input is its own public record. Take its original text, not edits.
  React ✅ only for a confirmed change. A written answer is sent, not read.
  Otherwise verify a public note before answering, independently of changes.
- Only registered commands win over replies. Reject a leading slash command on new
  prompts (including follow-ups), not on prefixed changes or answers. Use the
  result ticket for the question. Retire its line when it closes.
- Send only bounded regular files opened by name relative to the job descriptor,
  without following links. Join all reads and dialogs before releasing the lease.

## Sleep and continuation

- A round is a Job. Only a complete, reaped round can sleep. Keep its unlocked
  workspace (send only from `work/`, never `session/`), not a process or slot. On
  wake verify the original session file and Pi's state before the prompt.
- A follow-up reserves synchronously, reuses the original card and thread, and
  gets fresh approval and limits. Verify the new request in public before editing
  the card. Run must show that exact request. Use unique attempt IDs and bind
  question actions to their message. Finish the final card edit before allowing
  another round.
- Restore the sleeper only on a certain non-send, never with lost memory.
- Only board close fences sleepers and unstarted follow-ups. Join all deletions.
  Voice teardown never closes the board.
- Bind `tell_task` to round, running or asleep, and question at delegation. Refuse
  for 3 s from settlement, measured at input.
- Only `tell_task`, `/tell`, **Continue** and a leading bot mention in the task
  thread may wake. Reject nested `/task`. Route commands, then exact replies, then
  leading mentions. Never fall through from a task thread or a handled reply to a
  new task. Elsewhere a mention may include a resolved same-channel reply. Plain
  chat never reaches Pi. Reject older messages on state changes and bound recent
  IDs. Retire only this task’s pending result. Keep its history.

## Persistence and expiry

- Persistent records go only through `src/storage/`, off-loop, one private SQLite
  database per bot. Lock jobs/ separately. Persist posting and the guild counter
  together, running before prompt, stable outcome before results. Never replay.
  Keep a pending attempt separate from the last stable round. Store scrubbed
  previews, never raw input or voice history.
- Dynamic task buttons check guild, message, job, attempt and question. Keep lasts
  indefinitely. Stop keeping resets the 7 days after use. Failures retain files,
  not continuation rights.
- `PI_PROJECTS` is host-only. Parse a leading `#name` on new typed requests only,
  never materials or follow-ups. Voice uses a per-connection enum. Freeze and
  display the project and base before approval. Serialize management Git by common
  directory. Persist intent before add and verified identity before Pi. Never
  delete project records, worktrees or branches, even partial ones.
- Recheck registration, linked checkout, branch and session cwd before reuse. A
  failed Git check blocks this attempt, not future retries. Preserve the sleeper
  and Continue button on a certain non-send unless Pi memory is lost. Only cwd
  moves. Inputs, session and public `work/` stay in `jobs/<id>`.
- Only Expiry deletes ordinary jobs. Hold the reservation and directory lease and
  require an expired, idle, unkept SQLite record still identical at commit. Mark
  deleting before unlinking beneath the jobs fd. Resume only the same physical
  tree. Never follow links, guess at orphaned files or delete through a clock
  jump.

## Announcements and reminders

- Bind `task_result_sink()` for each unsettled round at admission, voice attach
  and clear. Never replay earlier events. Only verified cards get acceptance notes
  and request labels on scrubbed first paragraphs. Keep up to eight lines
  for 120 s.
- Join or the wake word adds a listener. Silence and lost links do not remove
  them. Leave, `/hangup` or losing the exact ear a listener depends on opts them
  out. Drop pending lines on clear, move or detach. Only clear preserves the
  audience for future events.
- Only `openai-live` can announce after gateway verification. Send each line once.
- For an unanswered question only, build a new connection-only reminder on a new
  permit’s first connection. At most three writes total, 60 s apart. Cue at the
  write, no extra history or visits. Let the model pick a pause. Never send over a
  pending or playing answer.
- For a minute, refusing a repeat from the model also gives that line, only to the
  same conversation, unless the task changed.

## Gateway loss and shutdown

- Disconnect and guild unavailability gate human input to Pi. Wait up to 60s
  before a write for RESUMED, complete READY or guild availability. Recheck
  permissions from `bot.get_guild` without yielding before writing.
- Fence boards on removal, absence at READY or unload. Own and join
  `board.aclose()`. Use `board.wait_settled()` in tests, not the session's
  short-work queue.
