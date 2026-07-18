"""Model Context Protocol servers exposing HERALD capabilities as tools.

Each module is an independent stdio MCP server backed by the same HERALD
components used by the agent graph — no logic is reimplemented:

* ``query_financials`` — exact XBRL metric lookups and cross-company comparison
* ``fetch_filing``      — resolve tickers, list filings, fetch 10-K sections
* ``search_documents``  — keyword search over a company's filings (on-demand BM25)
* ``search_web``        — SEC EDGAR full-text search across all filers

Run one with e.g. ``python -m mcp_servers.query_financials`` or the installed
``herald-mcp-financials`` script.
"""
