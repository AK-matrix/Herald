"""Tests for the EDGAR full-text search MCP server."""

from __future__ import annotations

import httpx

from herald.config import Settings
from mcp_servers.search_web import FullTextSearchHandler, build_server

_EFTS_RESPONSE = {
    "hits": {
        "total": {"value": 2},
        "hits": [
            {
                "_id": "0000320193-23-000106:aapl-20230930.htm",
                "_source": {
                    "display_names": ["Apple Inc.  (AAPL)  (CIK 0000320193)"],
                    "root_forms": ["10-K"],
                    "file_date": "2023-11-03",
                    "ciks": ["0000320193"],
                },
            },
            {
                "_id": "0000789019-23-000024:msft-20230630.htm",
                "_source": {
                    "display_names": ["Microsoft Corp  (MSFT)"],
                    "root_forms": ["10-K"],
                    "file_date": "2023-07-27",
                    "ciks": ["0000789019"],
                },
            },
        ],
    }
}


def _handler(settings: Settings, handler_fn) -> FullTextSearchHandler:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler_fn))
    return FullTextSearchHandler(settings, http_client=client)


async def test_search_formats_hits(settings: Settings) -> None:
    seen: dict[str, str] = {}

    def responder(request: httpx.Request) -> httpx.Response:
        seen["q"] = request.url.params.get("q", "")
        seen["forms"] = request.url.params.get("forms", "")
        return httpx.Response(200, json=_EFTS_RESPONSE)

    async with _handler(settings, responder) as handler:
        result = await handler.search("climate risk", forms=["10-K"], limit=10)

    assert seen["q"] == "climate risk"
    assert seen["forms"] == "10-K"
    assert result["total"] == 2
    assert result["results"][0]["companies"] == ["Apple Inc.  (AAPL)  (CIK 0000320193)"]
    assert result["results"][0]["document_id"].startswith("0000320193-23-000106")


async def test_limit_is_respected(settings: Settings) -> None:
    def responder(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_EFTS_RESPONSE)

    async with _handler(settings, responder) as handler:
        result = await handler.search("risk", limit=1)
    assert len(result["results"]) == 1


async def test_http_error_returns_error_dict(settings: Settings) -> None:
    def responder(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="server error")

    async with _handler(settings, responder) as handler:
        result = await handler.search("risk")
    assert "error" in result


async def test_build_server_registers_tool(settings: Settings) -> None:
    def responder(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_EFTS_RESPONSE)

    async with _handler(settings, responder) as handler:
        names = {tool.name for tool in await build_server(handler).list_tools()}
    assert names == {"search_filings_fulltext"}
