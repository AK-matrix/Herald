# HERALD

**A production-grade multi-agent system for financial document intelligence.** HERALD answers analyst-grade questions over SEC 10-K filings with numbers verified against EDGAR XBRL, cross-document comparison, an independent verification loop, and calibrated confidence — exposed over a streaming API.

[![CI](https://github.com/arnavkamath/herald/actions/workflows/ci.yml/badge.svg)](https://github.com/arnavkamath/herald/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

HERALD is not a RAG chatbot. It is a six-agent [LangGraph](https://langchain-ai.github.io/langgraph/) DAG with parallel branches and a conditional verification cycle, a three-stage retrieval stack (BM25 → dense → cross-encoder), cross-document entity resolution, empirically calibrated confidence, a Server-Sent-Events API, and an evaluation harness with automated ground truth.

---

## Architecture

```mermaid
flowchart TD
    subgraph Ingestion
        EDGAR[EDGAR API] --> SP[Section Parser]
        SP --> CH[Section-aware Chunker]
    end

    subgraph Retrieval
        CH --> BM25[BM25 Index]
        CH --> DENSE[ChromaDB Dense]
        XBRL[(EDGAR XBRL)]
        BM25 --> RRF[RRF Fusion]
        DENSE --> RRF
        RRF --> CE[Cross-Encoder Rerank]
    end

    Q([Query]) --> PLAN[Planner Agent]
    PLAN --> FIN[Financial Agent]
    PLAN --> TXT[Text Analyst Agent]
    FIN --> XBRL
    TXT --> CE
    FIN --> CMP[Comparison Agent<br/>fan-in barrier]
    TXT --> CMP
    CMP --> SYN[Synthesizer Agent]
    SYN --> VER[Verifier Agent<br/>independent XBRL re-query]
    VER -- mismatch, within retry budget --> SYN
    VER -- pass / budget exhausted --> CONF[Confidence Scorer<br/>calibrated]
    CONF --> OUT([Answer + Sources + Confidence + Audit Trail])
```

The **six agents**: Planner (query decomposition), Financial (XBRL numerical retrieval), Text Analyst (three-stage hybrid retrieval), Comparison (cross-company entity resolution), Synthesizer (structured draft), Verifier (independent numerical verification). A seventh node, the Confidence Scorer, computes a calibrated probability.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the design deep-dive and [docs/adr/](docs/adr/) for the decision records.

---

## Why the design choices matter

| Choice | Instead of | Why |
|--------|-----------|-----|
| **XBRL for numbers** | Text retrieval | XBRL gives the exact tagged value (Apple FY2023 revenue = `383,285,000,000`); text chunks round, paraphrase, or misattribute. |
| **Cross-encoder rerank** | BM25/dense score fusion | The cross-encoder scores query and document *jointly*, removing the false positives each first-stage retriever produces. |
| **Independent Verifier** | Re-showing retrieved context | A verifier that sees the same passage cannot catch an error copied from it; HERALD's Verifier re-queries XBRL from scratch. |
| **Isotonic calibration** | LLM self-reported confidence | Confidence is fit to empirical accuracy, so `0.85` means answers are right ~85% of the time — not a guess. |

---

## Benchmark

The evaluation harness (`herald/evaluation/`) scores the tiered question set: Tier 1 by exact numeric match against XBRL (automated ground truth), Tier 2/3 by RAGAS against expert reference answers.

> **These are design targets.** Producing the measured column requires ingesting the full 75-filing corpus and running the harness with live EDGAR + LLM access (`make benchmark`). The repository ships the harness and a schema-valid seed question set; it does not ship fabricated result numbers.

| Configuration | Tier 1 (numerical) | Tier 2 (RAGAS) | Tier 3 (comparative) |
|---------------|:---:|:---:|:---:|
| **HERALD full** — target | 91% | 0.76 | 72% |
| HERALD, no Verifier — target | 89% | 0.71 | 68% |
| BM25 + dense only — target | 75% | 0.64 | 58% |
| Single-agent RAG — target | 68% | 0.58 | 47% |

**Retrieval ablation (Tier 2 RAGAS, target):** BM25 `0.61` → Dense `0.64` → BM25+Dense (RRF) `0.68` → **+ cross-encoder `0.76`**.

**Calibration target:** ECE `0.07` on a 50-question held-out split.

Benchmark questions: [tier1.json](herald/evaluation/questions/tier1.json) · [tier2.json](herald/evaluation/questions/tier2.json) · [tier3.json](herald/evaluation/questions/tier3.json)

---

## Quickstart

```bash
# 1. Clone
git clone https://github.com/arnavkamath/herald.git && cd herald

# 2. Install (editable, with dev + eval extras)
make install                     # or: pip install -e ".[dev,eval]"

# 3. Configure — copy the example and fill in your keys
cp .env.example .env             # set HERALD_ANTHROPIC_API_KEY and HERALD_OPENAI_API_KEY

# 4. Start ChromaDB + Redis (+ Prometheus/Grafana)
make docker-up

# 5. Ingest one company's filings
make ingest TICKER=AAPL YEARS="2021 2022 2023"

# 6. Ask a question (streaming SSE)
curl -N -X POST http://localhost:8000/query/stream \
     -H 'content-type: application/json' \
     -d '{"query": "How did Apple gross margin trend FY2021-2023 and what drove it?"}'
```

Run the test suite and quality gates with `make test` and `make lint`.

---

## Tech stack

| Component | Technology | Why |
|-----------|-----------|-----|
| Agent orchestration | LangGraph | Native support for parallel branches, conditional edges, and the verification cycle. |
| Data contracts / config | Pydantic v2, pydantic-settings | Typed, validated wire formats and 12-factor configuration. |
| Numerical source | EDGAR XBRL | Exact, machine-readable US-GAAP facts — the verification oracle. |
| Sparse retrieval | rank-bm25 | Keyword precision on named entities and quoted language. |
| Dense retrieval | ChromaDB + OpenAI `text-embedding-3-small` | Semantic recall over paraphrase and theme. |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Joint query-document scoring; removes first-stage false positives. |
| Reasoning agents | Anthropic Claude | Planning, synthesis, and claim resolution. |
| Calibration | scikit-learn isotonic regression | Monotone, assumption-free confidence calibration. |
| API | FastAPI + sse-starlette | Async HTTP with per-agent SSE streaming. |
| Caching | SQLite (persistent) + Redis (session) | Immutable data persists; LLM syntheses are session-scoped. |
| Observability | Prometheus + Grafana | Request metrics and dashboards. |
| Logging | structlog | JSON in production, pretty in development. |

---

## MCP servers

HERALD ships four [Model Context Protocol](https://modelcontextprotocol.io)
servers so any MCP client (Claude Desktop, Claude Code) can call its capabilities
directly as tools — backed by the same components as the agent graph, and usable
with **only an EDGAR User-Agent** (no LLM/embedding keys):

| Server | Tools |
|--------|-------|
| `herald-mcp-financials` | exact XBRL metric lookup, supported-metric list, cross-company comparison |
| `herald-mcp-filings` | resolve ticker → CIK, list filings, fetch 10-K sections |
| `herald-mcp-documents` | keyword search over a company's 10-Ks (on-demand BM25) |
| `herald-mcp-fulltext` | SEC EDGAR full-text search across all filers |

Setup and client configuration: [mcp_servers/README.md](mcp_servers/README.md).

## Project layout

```
herald/
  agents/       planner, financial, text_analyst, comparison, synthesizer, verifier, confidence
  retrieval/    bm25, dense, cross_encoder, hybrid, query_router, entity_resolver, xbrl_client
  ingestion/    edgar_client, section_parser, chunker, pipeline
  evaluation/   benchmark, metrics, calibrator, ablation, questions/
  api/          server, routes, streaming (SSE)
  production/   circuit_breaker, cache, rate_limiter, audit_logger
  graph.py      the LangGraph DAG
  state.py      HeraldState
mcp_servers/    query_financials, fetch_filing, search_documents, search_web
tests/          unit, integration, eval, mcp
```

---

## License

MIT — see [LICENSE](LICENSE).
