"""Standalone stdlib RPC peer; deliberately no imports from the application."""

import json
import os
from pathlib import Path
import signal
import subprocess
import time
import sys

scenario = sys.argv[1]
trace = Path(sys.argv[2])
project = scenario == "project"
assert project or sys.argv[3:-4] == [
    "--mode",
    "rpc",
    "--offline",
    "--no-approve",
    "--append-system-prompt",
    "Write the result in the language of the request. Only the first paragraph is read "
    "aloud: give the answer itself there, such as the number or finding asked for, not "
    "just that it worked, in one or two short plain sentences. Then give details in "
    "Discord Markdown. Never reveal credentials. Use discord_ask only when you "
    "really need a decision from the person. People may continue this task later "
    "in the same folder with this conversation. Task files and Pi memory stay on the bot host for seven days after last use unless someone selects Keep. Use discord_send_file to share files.",
    "-e",
    str(Path(__file__).resolve().parents[2] / "src/ai_services/harness/pi_tools.ts"),
    "--model",
    "vendor/model",
]


assert Path(sys.argv[10]).is_file()
if project:
    task = Path(sys.argv[-3]).parent
    assert Path.cwd().name.endswith("-" + task.name)
    assert "--no-approve" in sys.argv
    assert str(task / "work") in sys.argv[8] and str(task / "inputs") in sys.argv[8]
else:
    assert Path.cwd().name == "work"
    task = Path.cwd().parent
folder = task / "session"
assert sys.argv[-4:-2] == ["--session-dir", str(folder)]
session = folder / f"stamp_{task.name}.jsonl"
waking = sys.argv[-2] == "--session"
if waking:
    assert sys.argv[-1] == str(session)
    history = session.read_text().splitlines()
else:
    assert sys.argv[-2:] == ["--session-id", task.name]
    history = []
verified = False


def record(line):
    with trace.open("a") as out:
        print(line, file=out)


def emit(kind, **fields):
    print(json.dumps(dict(type=kind, **fields), ensure_ascii=False), flush=True)


def ack(cmd, disposition):
    emit(
        "response",
        command=cmd["type"],
        id=cmd["id"],
        success=True,
        data={"disposition": disposition},
    )


def dialog(key="q", title="discord_ask", raw='{"question":"Which file?"}'):
    emit(
        "extension_ui_request",
        id=key,
        method="input",
        title="voicecordai:" + title,
        placeholder=raw,
    )


def finish():
    emit(
        "message_end",
        message={
            "role": "assistant",
            "stopReason": "stop",
            "content": [
                {"type": "thinking", "thinking": "MARKER"},
                {"type": "text", "text": "好了。\n\nA\u2028B\u2029C"},
            ],
        },
    )
    emit("agent_end", willRetry=False, messages=[])
    emit("agent_settled", aborted=False)


if scenario == "stubborn":
    signal.signal(signal.SIGTERM, lambda *_: record("TERM"))

for line in sys.stdin.buffer:
    cmd = json.loads(line)
    kind = cmd["type"]
    record(kind)
    if kind == "get_state":
        assert waking and not verified
        if scenario == "state_crash":
            sys.exit(2)
        if scenario == "state_eof":
            break
        if scenario == "state_failed":
            emit("response", command=kind, id=cmd["id"], success=False, error="MARKER")
            continue
        verified = True
        emit(
            "response",
            command=kind,
            id=cmd["id"],
            success=True,
            data={
                "sessionId": "other" if scenario == "wrong_id" else task.name,
                "sessionFile": str(session)
                + (".other" if scenario == "wrong_file" else ""),
                "messageCount": 0 if scenario == "empty_state" else len(history),
            },
        )
        continue
    if kind == "prompt" and scenario == "refused":
        emit("response", command=kind, id=cmd["id"], success=False, error="MARKER")
        break
    if kind == "prompt":
        assert verified == waking
        with session.open("a") as out:
            if project and not waking:
                print(
                    json.dumps(dict(type="session", id=task.name, cwd=str(Path.cwd()))),
                    file=out,
                )
            print(json.dumps(cmd["message"]), file=out)
        if project:
            assert (task / "work").is_dir()
            if waking:
                assert cmd["message"] == "#other still here"
            else:
                assert cmd["message"].splitlines()[0] == "Review"
                Path("added").write_text("changed")
            emit("agent_start")
            ack(cmd, "started")
            finish()
            continue
        if scenario in {"remember", "wrong_id", "wrong_file", "empty_state"}:
            if waking:
                assert json.loads(history[0]) == Path("poem").read_text()
                assert json.loads(history[0]) in (
                    "Sea",
                    "Question\nPRIVATE REQUEST sk-credential",
                )
                record("remembered")
            else:
                Path("poem").write_text(cmd["message"])
            scenario = "normal"
        elif scenario == "plain":
            assert (
                cmd["message"].partition("\n\nDiscord materials: ")[0] == "#app Review"
            )
            scenario = "normal"
        elif scenario.startswith("board_"):
            assert cmd["message"] == "Count the files\n*literally*"
            scenario = scenario.removeprefix("board_")
        else:
            assert cmd["message"] == "do it"
            assert task.name == "testjob"
        assert Path.cwd().stat().st_mode & 0o777 == 0o700
        assert not any(
            k in os.environ
            for k in ("DISCORD_TOKEN", "OPENAI_API_KEY", "GEMINI_API_KEY", "COPY")
        )
        print("MARKER" * 40000, file=sys.stderr, flush=True)
        if scenario == "inherited":
            # A separate session defeats group signals, and retains both pipes.
            subprocess.Popen(
                [sys.executable, "-c", "import time;time.sleep(2.1)"],
                start_new_session=True,
                stdin=subprocess.DEVNULL,
            )
            record(f"pid:{os.getpid()}")
        if scenario == "readonly":
            path = Path("readonly")
            path.mkdir()
            (path / "f").touch()
            (path / "link").symlink_to(trace.parent)
            path.chmod(0o500)
        if scenario == "exit":
            sys.exit(2)
        if scenario == "silent":
            continue
        if scenario == "handled":
            ack(cmd, "handled")
            continue
        emit("agent_start")
        ack(dict(cmd, type="steer"), "handled")
        ack(cmd, "started")
        emit("tool_execution_start", toolName="MARKER")
        emit("tool_execution_end", result="MARKER")
        if scenario == "pause":
            dialog(raw='{"question":"Which?","options":["A","B"]}')
        if scenario == "dialogs":
            dialog()
            dialog("bad", raw='{"question":"a","question":"b"}')
            dialog("unknown", "ask")
            dialog("wrong", raw='{"question":true}')
            refused = set()
            emit("extension_ui_request", method="notify", message="x" * 17000)
            emit(
                "extension_ui_request",
                id="editor",
                method="editor",
                prefill="x" * 17000,
            )
            dialog("large", raw=" " * 17000 + '{"question":"Which file?"}')
        if scenario in {"overflow", "duplicate"}:
            for n in range(33 if scenario == "overflow" else 2):
                dialog(str(n) if scenario == "overflow" else "same")
        if scenario == "files":
            replies = {}
            for n in range(6):
                name = f"notes-{n}"
                Path(name).write_bytes(b"actual file")
                dialog(
                    name,
                    "discord_send_file",
                    json.dumps({"name": name, "caption": "Here token=MARKER"}),
                )
        if scenario == "file":
            Path("notes").write_bytes(b"actual file")
            dialog(
                "file",
                "discord_send_file",
                '{"name":"notes","caption":"Here token=MARKER"}',
            )
        if scenario in {"settle", "refusal", "write_failure"}:
            if scenario in {"refusal", "write_failure"}:
                dialog("other", "not_ours")
            else:
                dialog()
        if scenario == "progress":
            for name in [
                "read",
                "ls",
                "find",
                "grep",
                "bash",
                "edit",
                "write",
                "MARKER",
            ]:
                emit("tool_execution_start", toolName=name, args="MARKER")
            finish()
        if scenario == "frames":
            emit(
                "message_end",
                message={"role": "assistant", "stopReason": "stop", "content": "stale"},
            )
            emit("agent_end", willRetry=True)
            emit("auto_retry_start")
            emit("agent_start")
            for size in [8 * 1024 * 1024, 8 * 1024 * 1024 + 1]:
                print('"' + ("x" * (size - 2)) + '"', flush=True)
            emit("extension_ui_request", id="ui", method="confirm")
        if scenario in {"big", "exact", "boundary", "replace_answer"}:
            answer = "字" * 200000
            if scenario in {"big", "replace_answer"}:
                answer += "x"
            if scenario == "boundary":
                answer = answer[:-6] + "CrossingKey"
            emit(
                "message_end",
                message={"role": "assistant", "stopReason": "stop", "content": answer},
            )
            if scenario == "replace_answer":
                emit("auto_retry_start")
                finish()
            else:
                emit("agent_settled", aborted=False)
        if scenario == "surrogate":
            print(
                json.dumps(
                    {
                        "type": "message_end",
                        "message": {
                            "role": "assistant",
                            "stopReason": "stop",
                            "content": "ok\ud83d",
                        },
                    }
                )
            )
            emit("agent_settled", aborted=False)
        if scenario == "crash":
            sys.exit(1)
        if scenario in {"normal", "readonly", "slow_eof"}:
            finish()
    elif kind == "steer":
        assert cmd["message"] == "Change 1 to this task:\nMARKER "
        if scenario == "ask":
            ack(cmd, "queued")
            dialog()
            change = cmd["message"]
            continue
        if scenario == "steer_timeout":
            continue
        if scenario == "steer_refused":
            emit("response", command=kind, id=cmd["id"], success=False, error="MARKER")
        elif scenario == "steer_wrong_id":
            ack(dict(cmd, id="other"), "queued")
        elif scenario != "steer_reverse":
            ack(cmd, "handled" if scenario == "steer_handled" else "queued")
        if scenario == "steer_eof":
            break
        if scenario == "steer_abort":
            continue
        if scenario == "steer_delay":
            for _ in range(400):
                if trace.with_suffix(".release").exists():
                    break
                time.sleep(0.01)
        if scenario != "steer_late":
            text = cmd["message"]
            if scenario == "steer_changed":
                text = text.rstrip()
            content = (
                text
                if scenario == "steer_reverse"
                else [{"type": "text", "text": text}]
            )
            emit("message_end", message={"role": "user", "content": content})
        if scenario == "steer_reverse":
            ack(cmd, "queued")
        finish()
    elif kind == "extension_ui_response":
        if scenario == "pause":
            record("answered:" + cmd["value"])
            continue
        if scenario == "dialogs":
            if cmd["id"] in {"bad", "unknown", "wrong", "large", "editor"}:
                assert cmd["cancelled"]
                refused.add(cmd["id"])
                if len(refused) == 5:
                    record("refused")
                continue
            assert cmd["value"] == "MARKER" and cmd["id"] == "q"
        elif scenario == "ask":
            assert cmd["value"] == "Notes" and cmd["id"] == "q"
            emit("message_end", message={"role": "user", "content": change})
        elif scenario == "files":
            replies[cmd["id"]] = cmd["value"]
            if len(replies) < 6:
                continue
            assert replies.pop("notes-5") == "File limit reached."
            assert set(replies.values()) == {"Sent."}
        elif scenario == "refusal":
            assert cmd["cancelled"] and cmd["id"] == "other"
        elif scenario == "write_failure":
            continue
        else:
            assert cmd["cancelled"] and cmd["id"] == "ui"
        finish()
    elif kind == "abort" and scenario != "stubborn":
        sys.exit(0)
record("EOF")
if scenario == "slow_eof":
    time.sleep(1.1)
    record("cleanup finished")
    sys.exit(0)
if scenario == "stubborn":
    while True:
        signal.pause()
