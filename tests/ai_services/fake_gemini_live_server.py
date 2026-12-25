"""Scriptable HTTP and WebSocket loopback for the real Gemini Interactions SDK."""

import asyncio
from typing import Any, Literal

from aiohttp import WSMsgType, web
from google.genai.interactions import ClientEvent, CreateModelInteraction
from pydantic import BaseModel, TypeAdapter, ValidationError

CLIENT_EVENT_ADAPTER: TypeAdapter[Any] = TypeAdapter(ClientEvent)


def find_pydantic_extras(obj: Any, path: str = "$") -> list[str]:
    """Recursively report any field that only passed via pydantic extra='allow'."""
    found: list[str] = []
    if isinstance(obj, BaseModel):
        extra = getattr(obj, "__pydantic_extra__", None) or {}
        for key in extra:
            found.append(f"{path}.{key} (on {type(obj).__name__})")
        for name in obj.model_fields_set:
            found.extend(find_pydantic_extras(obj.__dict__.get(name), f"{path}.{name}"))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            found.extend(find_pydantic_extras(item, f"{path}[{idx}]"))
    elif isinstance(obj, dict):
        for key, value in obj.items():
            found.extend(find_pydantic_extras(value, f"{path}.{key}"))
    return found


class FakeGeminiLiveServer:
    def __init__(self) -> None:
        self.creates: list[dict[str, Any]] = []
        self.cancels: list[str] = []
        self.frames: list[dict[str, Any]] = []
        self.connections: list[web.WebSocketResponse] = []
        self.invalid_frames: list[str] = []
        self.fail_create_status: int | None = None
        self.reject_connect: dict[str, Any] | Literal["eof"] | None = None
        self.reject_resumption: Literal[400, 404, 500, "ws"] | None = None
        self.connected_event = "interaction.connected"
        self.final_seconds = 7
        self.create_received = asyncio.Event()
        self.cancel_received = asyncio.Event()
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
            validated = CreateModelInteraction.model_validate(body)
        except ValidationError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        extras = find_pydantic_extras(validated)
        if extras:
            raise web.HTTPBadRequest(text=f"Unexpected extra fields: {extras}")
        await self.allow_create.wait()
        if self.fail_create_status is not None:
            return web.json_response(
                {"error": {"message": "Create failed"}},
                status=self.fail_create_status,
            )
        if body.get("previous_interaction_id"):
            if isinstance(self.reject_resumption, int):
                return web.json_response(
                    {"error": {"message": "Cannot resume"}},
                    status=self.reject_resumption,
                )
            self._resumed.add(identifier)
        return web.json_response(
            {"id": identifier, "status": "in_progress", "model": body["model"]}
        )

    async def _cancel(self, request):
        identifier = request.match_info["id"]
        self.cancels.append(identifier)
        self.cancel_received.set()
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
                try:
                    validated_frame = CLIENT_EVENT_ADAPTER.validate_python(frame)
                    extras = find_pydantic_extras(validated_frame)
                    if extras:
                        self.invalid_frames.append(f"Unexpected extra fields: {extras}")
                except ValidationError as exc:
                    self.invalid_frames.append(str(exc))
                self.frames.append(frame)
                self._frame_received.set()
                if frame["event_type"] == "interaction.connect":
                    if self.reject_connect == "eof":
                        await ws.close(code=1000)
                        break
                    if isinstance(self.reject_connect, dict):
                        await ws.send_json(self.reject_connect)
                    elif (
                        frame["id"] in self._resumed and self.reject_resumption == "ws"
                    ):
                        await ws.send_json(
                            {"event_type": "error", "error": {"code": "not_found"}}
                        )
                    else:
                        replies.append(
                            asyncio.create_task(
                                reply(
                                    self.allow_connected,
                                    {"event_type": self.connected_event},
                                )
                            )
                        )
                elif frame["event_type"] == "interaction.complete":
                    replies.append(
                        asyncio.create_task(
                            reply(
                                self.allow_completed,
                                {
                                    "event_type": "interaction.completed",
                                    "usage": {
                                        "total_audio_seconds": self.final_seconds
                                    },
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

    async def close_normal(self) -> None:
        await self.connections[-1].close(code=1000)

    def of_type(self, kind: str) -> list[dict[str, Any]]:
        return [frame for frame in self.frames if frame["event_type"] == kind]

    async def wait_for(self, kind: str, count: int = 1) -> dict[str, Any]:
        async with asyncio.timeout(3):
            while len(self.of_type(kind)) < count:
                self._frame_received.clear()
                await self._frame_received.wait()
        return self.of_type(kind)[count - 1]

    async def wait_for_create(self, count: int = 1) -> dict[str, Any]:
        async with asyncio.timeout(3):
            while len(self.creates) < count:
                self.create_received.clear()
                await self.create_received.wait()
        return self.creates[count - 1]

    async def wait_for_cancel(self, count: int = 1) -> str:
        async with asyncio.timeout(3):
            while len(self.cancels) < count:
                self.cancel_received.clear()
                await self.cancel_received.wait()
        return self.cancels[count - 1]
