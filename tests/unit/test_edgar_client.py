"""Unit tests for the async EDGAR client (no real network calls)."""

from __future__ import annotations

import httpx
import pytest

from herald.config import Settings
from herald.exceptions import EdgarError
from herald.ingestion.edgar_client import EdgarClient


def _client_with_handler(settings: Settings, handler: httpx.MockTransport) -> EdgarClient:
    http = httpx.AsyncClient(transport=handler, base_url="")
    return EdgarClient(settings, http_client=http)


async def test_get_cik_for_ticker_resolves_and_zero_pads(settings: Settings) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
                "1": {"cik_str": 789019, "ticker": "MSFT", "title": "Microsoft"},
            },
        )

    edgar = _client_with_handler(settings, httpx.MockTransport(handler))
    async with edgar:
        cik = await edgar.get_cik_for_ticker("aapl")
    assert cik == "0000320193"


async def test_unknown_ticker_raises(settings: Settings) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"0": {"cik_str": 1, "ticker": "IBM"}})

    edgar = _client_with_handler(settings, httpx.MockTransport(handler))
    async with edgar:
        with pytest.raises(EdgarError, match="not found"):
            await edgar.get_cik_for_ticker("AAPL")


async def test_retries_on_503_then_succeeds(settings: Settings) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(503, text="unavailable")
        return httpx.Response(200, json={"ok": True})

    edgar = _client_with_handler(settings, httpx.MockTransport(handler))
    async with edgar:
        result = await edgar.get_company_facts("0000320193")
    assert result == {"ok": True}
    assert calls["n"] == 3


async def test_non_retriable_404_raises_edgar_error(settings: Settings) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, text="not found")

    edgar = _client_with_handler(settings, httpx.MockTransport(handler))
    async with edgar:
        with pytest.raises(EdgarError, match=r"\[404\]"):
            await edgar.get_company_concept("0000320193", "Revenues")


async def test_user_agent_header_is_sent(settings: Settings) -> None:
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["ua"] = request.headers.get("User-Agent", "")
        return httpx.Response(200, json={})

    http = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        headers={"User-Agent": settings.edgar_user_agent},
    )
    async with EdgarClient(settings, http_client=http) as edgar:
        await edgar.get_submissions("0000320193")
    assert "arnavkamath2802@gmail.com" in seen["ua"]
