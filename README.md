# HERALD

**A production-grade multi-agent system for financial document intelligence** — a 6-agent LangGraph pipeline that answers analyst-grade questions over SEC filings with XBRL-verified numbers and calibrated confidence.

> Full architecture diagram, benchmark table, tech-stack table, and quickstart are added in the documentation phase. This README is expanded incrementally as the system is built out phase by phase (see [PRD implementation order](#status)).

## Status

Under active development following the phased implementation plan:

| Phase | Scope | State |
|-------|-------|-------|
| 0 | Project scaffolding, tooling, CI config | ✅ |
| 1 | Data foundation (EDGAR client, section parser, chunker, ingestion) | 🚧 |
| 2 | Three-stage retrieval (BM25 + dense + cross-encoder) + router | ⬜ |
| 3 | Financial + Planner agents, LangGraph wiring | ⬜ |
| 4 | Text Analyst + Synthesizer, parallel DAG | ⬜ |
| 5 | Verifier + Confidence + Comparison agents | ⬜ |
| 6 | Benchmark + isotonic calibration + ablation | ⬜ |
| 7 | FastAPI/SSE, production infra, Docker, docs | ⬜ |

## License

MIT — see [LICENSE](LICENSE).
