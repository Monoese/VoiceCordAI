"""Scriptable Realtime peer for tests using the installed OpenAI WebSocket client."""

import asyncio
import base64
import json
from typing import Any

import websockets
from openai.types.realtime import RealtimeClientEventParam, RealtimeServerEvent
from pydantic import TypeAdapter
from websockets.asyncio.server import ServerConnection
from websockets.exceptions import ConnectionClosed

_CLIENT = TypeAdapter(RealtimeClientEventParam)
_SERVER = TypeAdapter(RealtimeServerEvent)


class RealtimeServer:
    def __init__(self) -> None:
        self.frames: list[dict[str, Any]] = []
        self.changed = asyncio.Event()
        self.closed = asyncio.Event()
        self.auto_update = True

    async def __aenter__(self):
        self.server = await websockets.serve(
            self._handle, "127.0.0.1", 0, close_timeout=1
        )
        self.url = f"ws://127.0.0.1:{self.server.sockets[0].getsockname()[1]}/v1"
        return self

    async def __aexit__(self, *exc):
        self.server.close()
        await self.server.wait_closed()

    async def _handle(self, conn: ServerConnection):
        self.conn = conn
        self.path = conn.request.path
        self.auth = conn.request.headers.get("Authorization")
        try:
            await self.send(
                "session.created", session={"type": "realtime", "id": "sess_test"}
            )
            async for message in conn:
                frame = json.loads(message)
                _CLIENT.validate_python(frame)
                self.frames.append(frame)
                self.changed.set()
                if self.auto_update and frame["type"] == "session.update":
                    await self.send("session.updated", session=frame["session"])
        except ConnectionClosed:
            pass
        finally:
            self.closed.set()

    async def wait_frames(self, count: int):
        async with asyncio.timeout(3):
            while len(self.frames) < count:
                self.changed.clear()
                await self.changed.wait()

    @property
    def types(self):
        return [f["type"] for f in self.frames]

    async def send(self, kind: str, **fields):
        event = {"type": kind, "event_id": "evt", **fields}
        _SERVER.validate_python(event)
        await self.conn.send(json.dumps(event))

    async def committed(self, key="1"):
        await self.send("input_audio_buffer.committed", item_id="user_" + key)

    async def speech(self, key):
        await self.send(
            "input_audio_buffer.speech_started", audio_start_ms=0, item_id="user_" + key
        )

    async def user(self, key="1", *, text=None):
        await self.send(
            "conversation.item.input_audio_transcription.completed",
            item_id="user_" + key,
            content_index=0,
            transcript=text if text is not None else "question " + key,
            usage={"type": "duration", "seconds": 0.12},
        )

    async def created(self, key="1", **fields):
        await self.send(
            "response.created",
            response={"id": "resp_" + key, "status": "in_progress", **fields},
        )

    async def audio(self, pcm, key="1", *, item=None):
        await self.send(
            "response.output_audio.delta",
            response_id="resp_" + key,
            item_id=item or "item_" + key,
            content_index=0,
            output_index=0,
            delta=base64.b64encode(pcm).decode(),
        )

    async def assistant(self, key="1", *, text=None, item=None):
        await self.send(
            "response.output_audio_transcript.done",
            response_id="resp_" + key,
            item_id=item or "item_" + key,
            content_index=0,
            output_index=0,
            transcript=text if text is not None else "answer " + key,
        )

    async def done(self, key="1", status="completed", **fields):
        await self.send(
            "response.done", response={"id": "resp_" + key, "status": status, **fields}
        )

    async def calls(self, key="1", *texts, status="completed"):
        """The response ends with one call of `run_task` for each text."""
        output = [
            {
                "type": "function_call",
                "name": "run_task",
                "call_id": f"call_{key}_{n}",
                "arguments": json.dumps({"text": text}),
            }
            for n, text in enumerate(texts, 1)
        ]
        await self.done(key, status, output=output)
