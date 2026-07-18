"""Unit tests for the SQLite audit logger."""

from __future__ import annotations

from pathlib import Path

from herald.models import AgentTiming, AuditRecord
from herald.production.audit_logger import AuditLogger


def _record(query_id: str) -> AuditRecord:
    return AuditRecord(
        query_id=query_id,
        query="What was Apple revenue in FY2023?",
        model_used="claude-opus-4-8",
        total_input_tokens=100,
        total_output_tokens=50,
        timings=[AgentTiming(agent="planner", duration_ms=12.5)],
    )


async def test_record_and_fetch(tmp_path: Path) -> None:
    logger = AuditLogger(tmp_path / "audit.db")
    await logger.record(_record("q1"))
    fetched = await logger.get("q1")
    assert fetched is not None
    assert fetched.query_id == "q1"
    assert fetched.timings[0].agent == "planner"


async def test_persists_across_instances(tmp_path: Path) -> None:
    db = tmp_path / "audit.db"
    await AuditLogger(db).record(_record("q2"))
    assert (await AuditLogger(db).get("q2")) is not None


async def test_recent_returns_records(tmp_path: Path) -> None:
    logger = AuditLogger(tmp_path / "audit.db")
    await logger.record(_record("q1"))
    await logger.record(_record("q2"))
    recent = await logger.recent(limit=10)
    assert {r.query_id for r in recent} == {"q1", "q2"}


async def test_missing_record_returns_none(tmp_path: Path) -> None:
    assert (await AuditLogger(tmp_path / "audit.db").get("nope")) is None
