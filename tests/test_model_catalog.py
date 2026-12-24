"""Model advice uses only loopback HTTP and never requires real credentials."""

import asyncio
import logging
from contextlib import asynccontextmanager

import pytest
from aiohttp import web

from src.config.config import Config
from src.ai_services import model_catalog
from src.ai_services.model_catalog import check_configured_models, find_newer_model


@pytest.mark.parametrize(
    "configured, available, expected",
    [
        (
            "gpt-live-1.1",
            ["gpt-live-1.2", "gpt-live-1.10", "gpt-live-1.9"],
            "gpt-live-1.10",
        ),
        (
            "gemini-live-duplex-1",
            ["gemini-live-3", "gemini-live-duplex-2"],
            "gemini-live-duplex-2",
        ),
        (
            "gpt-live-1.2",
            ["gpt-live-1.1", "gpt-live-1.2", "gpt-live-1.3-2026-10-01"],
            None,
        ),
        (
            "gpt-live-1.2-2026-01-01",
            ["gpt-live-1.2-2026-02-01"],
            "gpt-live-1.2-2026-02-01",
        ),
        (
            "gpt-realtime-2.1-mini",
            ["gpt-realtime-3", "gpt-realtime-2.2-mini"],
            "gpt-realtime-2.2-mini",
        ),
        ("gpt-realtime-2.1", ["gpt-realtime-3-mini", "gpt-realtime-mini-3"], None),
        ("gpt-6-luna", ["gpt-7", "gpt-6.1-luna"], "gpt-6.1-luna"),
        ("gpt-live", ["gpt-live-1.2", "gpt-live-2026-12-01"], None),
    ],
)
def test_find_newer_model(configured, available, expected):
    assert find_newer_model(configured, iter(available)) == expected


@asynccontextmanager
async def catalog_server(handler):
    app = web.Application()
    app.router.add_get("/{version}/models", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        base = f"http://127.0.0.1:{runner.addresses[0][1]}"
        yield {"base_urls": {"OpenAI": base + "/v1", "Gemini": base + "/v1beta"}}
    finally:
        await runner.cleanup()


@pytest.fixture(autouse=True)
def configured(monkeypatch):
    monkeypatch.setattr(Config, "OPENAI_API_KEY", "secret-openai")
    monkeypatch.setattr(Config, "GEMINI_API_KEY", "secret-gemini")
    monkeypatch.setattr(Config, "LIVE_MODEL", "gpt-live-1.1")
    monkeypatch.setattr(Config, "LIVE_BACKEND_MODEL", "gpt-6-luna")
    monkeypatch.setattr(Config, "GEMINI_LIVE_MODEL", "gemini-live-duplex-1")
    monkeypatch.setattr(Config, "OPENAI_REALTIME_MODEL_NAME", "gpt-realtime-2.1-mini")
    monkeypatch.setattr(Config, "GEMINI_REALTIME_MODEL_NAME", "gemini-live-1")


@pytest.mark.asyncio
async def test_model_advice_and_header_isolation(caplog):
    requests = {}

    async def handler(request):
        requests[request.path_qs] = (
            request.headers.get("Authorization"),
            request.headers.get("x-goog-api-key"),
        )
        if request.path == "/v1/models":
            return web.json_response(
                {"data": [{"id": "gpt-live-1.1"}, {"id": "gpt-live-1.2"}]}
            )
        return web.json_response(
            {
                "models": [
                    {"name": "models/gemini-live-duplex-1"},
                    {"name": "models/gemini-live-duplex-2"},
                ]
            }
        )

    with caplog.at_level(logging.DEBUG):
        async with catalog_server(handler) as urls:
            await check_configured_models(**urls)
    assert requests == {
        "/v1/models": ("Bearer secret-openai", None),
        "/v1beta/models": (None, "secret-gemini"),
    }
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 3
    for vendor, model in (
        ("OpenAI", "gpt-realtime-2.1-mini"),
        ("OpenAI", "gpt-6-luna"),
        ("Gemini", "gemini-live-1"),
    ):
        assert any(vendor in message and model in message for message in warnings)
    assert (
        "Newer OpenAI model available: gpt-live-1.2 (currently configured: gpt-live-1.1)."
        in caplog.messages
    )
    assert (
        "Newer Gemini model available: gemini-live-duplex-2 (currently configured: gemini-live-duplex-1)."
        in caplog.messages
    )
    assert "secret-openai" not in caplog.text and "secret-gemini" not in caplog.text


@pytest.mark.asyncio
async def test_gemini_checks_later_pages_before_warning(caplog, monkeypatch):
    monkeypatch.setattr(Config, "OPENAI_API_KEY", None)
    pages = []

    async def handler(request):
        token = request.query.get("pageToken")
        pages.append(token)
        if token is None:
            return web.json_response(
                {
                    "models": [{"name": "models/gemini-live-1"}],
                    "nextPageToken": "second",
                }
            )
        return web.json_response({"models": [{"name": "models/gemini-live-duplex-1"}]})

    async with catalog_server(handler) as urls:
        await check_configured_models(**urls)
    assert pages == [None, "second"]
    assert not [
        record for record in caplog.records if record.levelno >= logging.WARNING
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["timeout", "invalid", "http", "empty"])
async def test_failed_or_empty_catalog_is_silent(caplog, failure, monkeypatch):
    monkeypatch.setattr(Config, "GEMINI_API_KEY", None)
    paths = []

    async def handler(request):
        paths.append(request.path)
        if failure == "timeout":
            await asyncio.sleep(0.15)
        if failure == "empty":
            return web.json_response({"data": []})
        return web.Response(
            status=500 if failure == "http" else 200, text="secret-openai"
        )

    with caplog.at_level(logging.DEBUG):
        async with catalog_server(handler) as urls:
            await check_configured_models(
                timeout_s=0.05 if failure == "timeout" else 2, **urls
            )
    assert paths == ["/v1/models"]
    assert "secret-openai" not in caplog.text
    records = [r for r in caplog.records if r.name == model_catalog.__name__]
    if failure == "empty":
        assert not records
    else:
        (record,) = records
        assert record.levelno == logging.DEBUG
        assert record.getMessage().startswith("Model catalog check skipped (")
        if failure == "timeout":
            assert "Timeout" in record.getMessage()


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [400, 401, 403])
async def test_refused_key_is_reported_without_the_key(caplog, status, monkeypatch):
    monkeypatch.setattr(Config, "GEMINI_API_KEY", None)

    async def handler(_request):
        return web.Response(status=status, text="Incorrect API key: secret-openai")

    async with catalog_server(handler) as urls:
        await check_configured_models(**urls)
    (warning,) = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert f"HTTP {status}" in warning.getMessage()
    assert "OPENAI_API_KEY" in warning.getMessage()
    assert "secret-openai" not in caplog.text
