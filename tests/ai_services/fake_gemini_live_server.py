"""Scriptable HTTP and WebSocket loopback for the real Gemini Interactions SDK."""

import asyncio
from typing import Any, Literal

from aiohttp import WSMsgType, web
from google.genai.interactions import CreateModelInteraction
from pydantic import ValidationError


class FakeGeminiLiveServer:
    def __init__(self) -> None:
        self.creates: list[dict[str, Any]] = []
        self.cancels: list[str] = []
        self.frames: list[dict[str, Any]] = []
        self.connections: list[web.WebSocketResponse] = []
        self.reject_resumption: Literal[400, 404, 500, "ws"] | None = None
        self.connected_event = "interaction.connected"
        self.final_seconds = 7
        self.create_received = asyncio.Event()
        self.allow_create = asyncio.Event()
        self.allow_connected = asyncio.Event()
        self.allow_completed = asyncio.Event()
        self.allow_create.set()
        self.allow_connected.set()
        self.allow_completed.set()
        self._frame_received = asyncio.Event()
        self._resumed: set[str] = set()

    async def __aenter__(self):
        app = web.Application()
        app.router.add_post("/v1beta/interactions", self._create)
        app.router.add_post("/v1beta/interactions/{id}/cancel", self._cancel)
        app.router.add_post("/v1beta/interactions/{id}:cancel", self._cancel)
        app.router.add_get("/v1beta/interactions/live", self._live)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        await web.TCPSite(self.runner, "127.0.0.1", 0).start()
        self.base_url = f"http://127.0.0.1:{self.runner.addresses[0][1]}"
        return self

    async def __aexit__(self, *exc):
        self.allow_create.set()
        for ws in self.connections:
            await ws.close()
        await self.runner.cleanup()

    async def _create(self, request):
        body = await request.json()
        self.creates.append(body)
        self.create_received.set()
        identifier = f"int_{len(self.creates)}"
        try:
            CreateModelInteraction.model_validate(body)
        except ValidationError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        await self.allow_create.wait()
        if body.get("previous_interaction_id"):
            if isinstance(self.reject_resumption, int):
                return web.json_response(
                    {"error": {"message": "Cannot resume"}}, status=self.reject_resumption
                )
            self._resumed.add(identifier)
        return web.json_response(
            {"id": identifier, "status": "in_progress", "model": body["model"]}
        )

    async def _cancel(self, request):
        identifier = request.match_info["id"]
        self.cancels.append(identifier)
        return web.json_response({"id": identifier, "status": "cancelled"})

    async def _live(self, request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        self.connections.append(ws)
        self._transport = request.transport

        async def reply(barrier, event):
            await barrier.wait()
            await ws.send_json(event)

        # Continue reading cancel and unexpected early audio while replies are held.
        replies = []
        try:
            async for message in ws:
                if message.type != WSMsgType.TEXT:
                    break
                frame = message.json()
                self.frames.append(frame)
                self._frame_received.set()
                if frame["event_type"] == "interaction.connect":
                    if frame["id"] in self._resumed and self.reject_resumption == "ws":
                        await ws.send_json({"event_type": "error", "error": {"code": "not_found"}})
                    else:
                        replies.append(
                            asyncio.create_task(
                                reply(self.allow_connected, {"event_type": self.connected_event})
                            )
                        )
                elif frame["event_type"] == "interaction.complete":
                    replies.append(
                        asyncio.create_task(
                            reply(
                                self.allow_completed,
                                {
                                    "event_type": "interaction.completed",
                                    "usage": {"total_audio_seconds": self.final_seconds},
                                },
                            )
                        )
                    )
        finally:
            for task in replies:
                task.cancel()
            await asyncio.gather(*replies, return_exceptions=True)
        return ws

    async def send(self, event: dict[str, Any]) -> None:
        await self.connections[-1].send_json(event)

    async def drop(self) -> None:
        self._transport.abort()

    def of_type(self, kind: str) -> list[dict[str, Any]]:
        return [frame for frame in self.frames if frame["event_type"] == kind]

    async def wait_for(self, kind: str, count: int = 1) -> dict[str, Any]:
        async with asyncio.timeout(3):
            while len(self.of_type(kind)) < count:
                self._frame_received.clear()
                await self._frame_received.wait()
        return self.of_type(kind)[count - 1]
