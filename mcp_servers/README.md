# HERALD MCP servers

Four [Model Context Protocol](https://modelcontextprotocol.io) servers that
expose HERALD's capabilities as tools any MCP client (Claude Desktop, Claude
Code, …) can call. They are backed by the same components as the agent graph —
nothing is reimplemented.

All four run over stdio and need **only a descriptive EDGAR User-Agent** — no
LLM or embedding API keys — so they are usable out of the box.

## Servers and tools

| Server | Module / script | Tools |
|--------|-----------------|-------|
| Financials | `mcp_servers.query_financials` / `herald-mcp-financials` | `get_financial_metric`, `list_supported_metrics`, `compare_metric` |
| Filings | `mcp_servers.fetch_filing` / `herald-mcp-filings` | `resolve_ticker`, `list_filings`, `get_filing_sections` |
| Documents | `mcp_servers.search_documents` / `herald-mcp-documents` | `search_filings` (on-demand BM25 over a company's 10-Ks) |
| Full-text | `mcp_servers.search_web` / `herald-mcp-fulltext` | `search_filings_fulltext` (SEC EDGAR full-text search, all filers) |

`get_financial_metric` returns the exact XBRL value with its source concept and
filing accession; `compare_metric` returns a fiscal-calendar-aligned comparison
table with misalignment flags.

## Running a server

```bash
pip install -e .    # installs the herald-mcp-* scripts

# either form works:
python -m mcp_servers.query_financials
herald-mcp-financials
```

## Configuring a client

SEC requires a descriptive User-Agent with a contact email on every request; set
it via `HERALD_EDGAR_USER_AGENT`.

**Claude Code** (`.mcp.json` in your project, or `claude mcp add`):

```json
{
  "mcpServers": {
    "herald-financials": {
      "command": "python",
      "args": ["-m", "mcp_servers.query_financials"],
      "env": { "HERALD_EDGAR_USER_AGENT": "Your Name your.email@example.com" }
    },
    "herald-filings": {
      "command": "python",
      "args": ["-m", "mcp_servers.fetch_filing"],
      "env": { "HERALD_EDGAR_USER_AGENT": "Your Name your.email@example.com" }
    },
    "herald-documents": {
      "command": "python",
      "args": ["-m", "mcp_servers.search_documents"],
      "env": { "HERALD_EDGAR_USER_AGENT": "Your Name your.email@example.com" }
    },
    "herald-fulltext": {
      "command": "python",
      "args": ["-m", "mcp_servers.search_web"],
      "env": { "HERALD_EDGAR_USER_AGENT": "Your Name your.email@example.com" }
    }
  }
}
```

**Claude Desktop** uses the same shape in `claude_desktop_config.json`. Point
`command` at the interpreter (or the installed `herald-mcp-*` script) where
HERALD is installed.

## Example calls

```
get_financial_metric(ticker="AAPL", metric="revenue", fiscal_year=2023)
  → { "value": 383285000000, "unit": "USD",
      "source_xbrl_concept": "RevenueFromContractWithCustomerExcludingAssessedTax",
      "flag": "found", ... }

compare_metric(tickers=["MSFT", "GOOGL"], metric="rd_intensity_pct", fiscal_year=2023)
  → comparison table + fiscal-calendar alignment flags

search_filings(query="gross margin drivers", ticker="AAPL", years=[2023])
  → top section-aware chunks from Apple's FY2023 10-K
```
