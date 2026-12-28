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
assert sys.argv[3:] == [
    "--mode",
    "rpc",
    "--no-session",
    "--offline",
    "--no-approve",
    "--append-system-prompt",
    "Write the result in the language of the request. Only the first paragraph is read "
    "aloud: give the answer itself there, such as the number or finding asked for, not "
    "just that it worked, in one or two short plain sentences. Then give details in "
    "Discord Markdown. Never reveal credentials.",
    "--model",
    "vendor/model",
]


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
    if kind == "prompt" and scenario == "refused":
        emit("response", command=kind, id=cmd["id"], success=False, error="MARKER")
        break
    if kind == "prompt":
        if scenario.startswith("board_"):
            assert cmd["message"] == "Count the files\n*literally*"
            scenario = scenario.removeprefix("board_")
        else:
            assert cmd["message"] == "do it"
            assert Path.cwd().name == "testjob"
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
