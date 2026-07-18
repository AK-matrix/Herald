"""SQLite-backed audit trail.

Every query produces a complete :class:`~herald.models.AuditRecord` — the
execution plan, per-agent timings, verification breakdown, confidence
components, model, tokens, and cost. Records are stored as JSON and are queryable
for later analysis. Blocking I/O is offloaded to a worker thread.
"""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path

from herald.logging import get_logger
from herald.models import AuditRecord

logger = get_logger(__name__)


class AuditLogger:
    """Persists and retrieves per-query audit records."""

    def __init__(self, db_path: str | Path) -> None:
        """Initialise the logger, creating the table if needed."""
        self._path = str(db_path)
        Path(self._path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS audit "
                "(query_id TEXT PRIMARY KEY, created_at TEXT NOT NULL, record TEXT NOT NULL)"
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._path)

    async def record(self, audit: AuditRecord) -> None:
        """Persist an audit record (overwriting any with the same query id)."""
        await asyncio.to_thread(self._record_sync, audit)
        logger.info("audit.recorded", query_id=audit.query_id)

    async def get(self, query_id: str) -> AuditRecord | None:
        """Fetch a single audit record by query id."""
        return await asyncio.to_thread(self._get_sync, query_id)

    async def recent(self, limit: int = 50) -> list[AuditRecord]:
        """Return the most recent audit records, newest first."""
        return await asyncio.to_thread(self._recent_sync, limit)

    def _record_sync(self, audit: AuditRecord) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO audit (query_id, created_at, record) VALUES (?, ?, ?) "
                "ON CONFLICT(query_id) DO UPDATE SET record = excluded.record",
                (audit.query_id, audit.created_at.isoformat(), audit.model_dump_json()),
            )
            connection.commit()

    def _get_sync(self, query_id: str) -> AuditRecord | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT record FROM audit WHERE query_id = ?", (query_id,)
            ).fetchone()
        return AuditRecord.model_validate_json(row[0]) if row is not None else None

    def _recent_sync(self, limit: int) -> list[AuditRecord]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT record FROM audit ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [AuditRecord.model_validate_json(row[0]) for row in rows]
