"""Async EDGAR client with rate limiting and retry logic.

Wraps the two SEC hosts HERALD depends on:

* ``data.sec.gov`` — structured JSON: submissions and XBRL company facts.
* ``www.sec.gov`` — the ticker→CIK map and raw filing documents.

All requests carry the SEC-required descriptive ``User-Agent`` and pass through
an :class:`~herald.production.rate_limiter.AsyncTokenBucket` so the client never
exceeds SEC's 10 req/s limit. Transient failures (429 / 5xx / transport errors)
are retried with exponential backoff.
"""

from __future__ import annotations

from types import TracebackType
from typing import Any

import httpx
from tenacity import (
    AsyncRetrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from herald.config import Settings
from herald.exceptions import EdgarError
from herald.logging import get_logger
from herald.production.rate_limiter import AsyncTokenBucket

logger = get_logger(__name__)

_RETRIABLE_STATUS = frozenset({429, 500, 502, 503, 504})
_WWW_BASE_URL = "https://www.sec.gov"
_TICKER_MAP_URL = f"{_WWW_BASE_URL}/files/company_tickers.json"
_MAX_ATTEMPTS = 4
_TIMEOUT_SECONDS = 30.0


def _is_retriable(exc: BaseException) -> bool:
    """Return whether an exception should trigger a retry."""
    if isinstance(exc, httpx.TransportError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in _RETRIABLE_STATUS
    return False


class EdgarClient:
    """Rate-limited, retrying async client for the SEC EDGAR APIs.

    Use as an async context manager so the underlying HTTP connection pool is
    closed deterministically::

        async with EdgarClient(settings) as edgar:
            facts = await edgar.get_company_facts(cik)
    """

    def __init__(
        self,
        settings: Settings,
        *,
        rate_limiter: AsyncTokenBucket | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        """Initialise the client.

        Args:
            settings: Application settings (user agent, base URL, rate limit).
            rate_limiter: Shared token bucket; one is created if omitted.
            http_client: Injectable HTTP client, primarily for testing. When
                omitted a pooled :class:`httpx.AsyncClient` is created and owned
                by this instance.
        """
        self._settings = settings
        self._rate_limiter = rate_limiter or AsyncTokenBucket(settings.edgar_rate_limit_per_sec)
        self._owns_client = http_client is None
        self._http = http_client or httpx.AsyncClient(
            headers={"User-Agent": settings.edgar_user_agent},
            timeout=_TIMEOUT_SECONDS,
            follow_redirects=True,
        )

    async def __aenter__(self) -> EdgarClient:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the HTTP client if this instance owns it."""
        if self._owns_client:
            await self._http.aclose()

    # -- public API ---------------------------------------------------------

    async def get_cik_for_ticker(self, ticker: str) -> str:
        """Resolve a ticker symbol to its zero-padded 10-digit CIK.

        Args:
            ticker: Case-insensitive ticker symbol (e.g. ``"AAPL"``).

        Returns:
            The 10-digit zero-padded CIK string.

        Raises:
            EdgarError: If the ticker is not present in SEC's mapping.
        """
        mapping = await self._get_json(_TICKER_MAP_URL)
        target = ticker.upper()
        for entry in mapping.values():
            if str(entry["ticker"]).upper() == target:
                return f"{int(entry['cik_str']):010d}"
        raise EdgarError(f"ticker {ticker!r} not found in EDGAR company map")

    async def get_submissions(self, cik: str) -> dict[str, Any]:
        """Fetch the submissions index for a company."""
        url = f"{self._settings.edgar_base_url}/submissions/CIK{cik}.json"
        return await self._get_json(url)

    async def get_company_facts(self, cik: str) -> dict[str, Any]:
        """Fetch the full XBRL company-facts document for a company."""
        url = f"{self._settings.edgar_base_url}/api/xbrl/companyfacts/CIK{cik}.json"
        return await self._get_json(url)

    async def get_company_concept(
        self, cik: str, concept: str, taxonomy: str = "us-gaap"
    ) -> dict[str, Any]:
        """Fetch every reported value for a single XBRL concept.

        Args:
            cik: Zero-padded 10-digit CIK.
            concept: XBRL concept local name (e.g.
                ``"RevenueFromContractWithCustomerExcludingAssessedTax"``).
            taxonomy: Taxonomy namespace, default ``us-gaap``.

        Raises:
            EdgarError: If the concept is not reported by the company (404).
        """
        url = (
            f"{self._settings.edgar_base_url}/api/xbrl/companyconcept/"
            f"CIK{cik}/{taxonomy}/{concept}.json"
        )
        return await self._get_json(url)

    async def fetch_document(self, url: str) -> str:
        """Fetch a raw filing document (HTML/text) by absolute URL."""
        return await self._get_text(url)

    # -- internal request plumbing -----------------------------------------

    async def _get_json(self, url: str) -> dict[str, Any]:
        """Rate-limited, retried GET returning parsed JSON."""
        response = await self._request(url)
        return response.json()  # type: ignore[no-any-return]

    async def _get_text(self, url: str) -> str:
        """Rate-limited, retried GET returning the response body as text."""
        response = await self._request(url)
        return response.text

    async def _request(self, url: str) -> httpx.Response:
        """Execute a GET with rate limiting, retries, and error translation.

        Raises:
            EdgarError: If the request still fails after all retry attempts.
        """
        try:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(_MAX_ATTEMPTS),
                wait=wait_exponential(multiplier=0.5, max=8.0),
                retry=retry_if_exception(_is_retriable),
                reraise=True,
            ):
                with attempt:
                    await self._rate_limiter.acquire()
                    response = await self._http.get(url)
                    response.raise_for_status()
                    return response
        except httpx.HTTPStatusError as exc:
            raise EdgarError(f"EDGAR request failed [{exc.response.status_code}]: {url}") from exc
        except httpx.HTTPError as exc:
            raise EdgarError(f"EDGAR request error: {url}") from exc
        raise EdgarError(f"EDGAR request exhausted retries: {url}")  # pragma: no cover
