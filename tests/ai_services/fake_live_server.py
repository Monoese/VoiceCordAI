"""Scriptable loopback peer for the real OpenAI Live WebSocket transport."""

import asyncio
import json
import re
import time
from typing import Any, Literal
from urllib.parse import parse_qs, urlsplit

import websockets
from websockets.asyncio.server import ServerConnection
from websockets.exceptions import ConnectionClosed


class FakeLiveWSServer:
    """Record all upgrades and frames, including failed forks and early audio."""

    def __init__(self) -> None:
        self.paths: list[str] = []
        self.queries: list[dict[str, list[str]]] = []
        self.headers: list[dict[str, str]] = []
        self.frames: list[dict[str, Any]] = []
        self.connections: list[ServerConnection] = []
        self.fork_failure: Literal[400, 404, "error", "timeout"] | None = None
        self.echo_store: bool | Literal["requested"] | None = "requested"
        self.final_seconds = 7.25
        self.upgrade_requested = asyncio.Event()
        self.start_received = asyncio.Event()
        self.close_received = asyncio.Event()
        self.allow_upgrade = asyncio.Event()
        self.allow_started = asyncio.Event()
        self.allow_closed = asyncio.Event()
        self.allow_upgrade.set()
        self.allow_started.set()
        self.allow_closed.set()
        self._frame_received = asyncio.Event()

    async def __aenter__(self):
        self.server = await websockets.serve(
            self._handle, "127.0.0.1", 0, process_request=self._upgrade, close_timeout=1
        )
        self.port = self.server.sockets[0].getsockname()[1]
        self.base_url = f"ws://127.0.0.1:{self.port}/v1"
        return self

    async def __aexit__(self, *exc):
        self.allow_upgrade.set()
        self.allow_started.set()
        self.allow_closed.set()
        self.server.close()
        await self.server.wait_closed()

    async def _upgrade(self, conn, request):
        url = urlsplit(request.path)
        self.paths.append(url.path)
        self.queries.append(parse_qs(url.query))
        self.headers.append(dict(request.headers.raw_items()))
        self.upgrade_requested.set()
        await self.allow_upgrade.wait()
        if re.fullmatch(r"/v1/live/sessions/[^/]+/fork", url.path):
            if isinstance(self.fork_failure, int):
                return conn.respond(self.fork_failure, "Cannot fork")
        elif url.path != "/v1/live/sessions":
            return conn.respond(404, "Unknown Live endpoint")
        return None

    async def _handle(self, conn: ServerConnection) -> None:
        self.connections.append(conn)
        is_fork = urlsplit(conn.request.path).path.endswith("/fork")
        session = {
            "id": f"sess_{len(self.connections)}",
            "status": "active",
            "model": "gpt-live-1.1",
            "expires_at": int(time.time()) + 600,
        }

        # Keep recording frames even while the server's reply is held back.
        async def started() -> None:
            await self.allow_started.wait()
            await conn.send(
                json.dumps(
                    {"type": "session.started", "event_id": "start", "session": session}
                )
            )

        reply = None
        try:
            async for message in conn:
                frame = json.loads(message)
                self.frames.append(frame)
                self._frame_received.set()
                if frame["type"] == "session.start":
                    self.start_received.set()
                    if is_fork and self.fork_failure == "timeout":
                        continue
                    if is_fork and self.fork_failure == "error":
                        await conn.send(
                            json.dumps(
                                {
                                    "type": "error",
                                    "event_id": "reject",
                                    "error": {
                                        "type": "invalid_request_error",
                                        "code": "missing",
                                        "message": "No such session",
                                    },
                                }
                            )
                        )
                        continue
                    if self.echo_store is not None:
                        session["store"] = (
                            frame["session"]["store"]
                            if self.echo_store == "requested"
                            else self.echo_store
                        )
                    reply = asyncio.create_task(started())
                elif frame["type"] == "session.close":
                    self.close_received.set()
                    await self.allow_closed.wait()
                    await conn.send(
                        json.dumps(
                            {
                                "type": "session.closed",
                                "event_id": "closed",
                                "session": session,
                                "reason": "close_requested",
                                "usage": {"seconds": self.final_seconds},
                            }
                        )
                    )
        except ConnectionClosed:
            pass
        finally:
            if reply is not None:
                reply.cancel()
                await asyncio.gather(reply, return_exceptions=True)

    async def wait_frames(self, count: int) -> None:
        async with asyncio.timeout(3):
            while len(self.frames) < count:
                self._frame_received.clear()
                await self._frame_received.wait()

    async def send(self, event: dict[str, Any]) -> None:
        await self.connections[-1].send(json.dumps(event))

    async def delegate(
        self, key: str, text: str, offset: int, *, late: bool = False
    ) -> None:
        event = {
            "type": "session.delegation.created",
            "delegation": {"id": key, "type": "delegation", "target": "client"},
            "offset_ms": offset,
        }
        delta = {
            "type": "session.input_transcript.delta",
            "event_id": "t-" + key,
            "delta": text,
            "start_ms": offset - 100,
            "end_ms": offset,
        }
        for frame in (event, delta) if late else (delta, event):
            await self.send(frame)

    async def parallel_cards(self, n: int) -> None:
        await self.send(
            {
                "type": "session.delegation.created",
                "offset_ms": 0,
                "delegation": {"id": "d", "target": "responses", "response_id": "r"},
            }
        )
        for index in reversed(range(n)):
            await self.send(
                {
                    "type": "response.event",
                    "delegation_id": "d",
                    "event": {
                        "type": "response.output_item.done",
                        "output_index": index,
                        "item": {
                            "type": "function_call",
                            "call_id": str(index),
                            "name": "post_card",
                            "arguments": json.dumps(
                                {"title": "Card", "body": str(index)}
                            ),
                        },
                    },
                }
            )
        await self.send(
            {
                "type": "response.event",
                "delegation_id": "d",
                "event": {
                    "type": "response.completed",
                    "response": {"id": "r", "output": []},
                },
            }
        )

    def drop(self) -> None:
        self.connections[-1].transport.abort()
