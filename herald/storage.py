"""In-memory chunk storage.

A lightweight :class:`~herald.repositories.ChunkRepository` used for tests, the
ingestion pilot, and as the backing store the dense retriever indexes. It keeps
insertion order and deduplicates on chunk id so re-ingesting a filing is safe.
"""

from __future__ import annotations

from herald.models import Chunk
from herald.repositories import ChunkRepository


class InMemoryChunkRepository(ChunkRepository):
    """A simple dict-backed chunk store preserving insertion order."""

    def __init__(self) -> None:
        self._chunks: dict[str, Chunk] = {}

    async def add(self, chunks: list[Chunk]) -> None:
        """Persist chunks, overwriting any existing entry with the same id."""
        for chunk in chunks:
            self._chunks[chunk.id] = chunk

    async def get_all(self, *, ticker: str | None = None) -> list[Chunk]:
        """Return stored chunks, optionally filtered by ticker."""
        chunks = list(self._chunks.values())
        if ticker is None:
            return chunks
        target = ticker.upper()
        return [c for c in chunks if c.ticker == target]

    async def count(self) -> int:
        """Return the number of stored chunks."""
        return len(self._chunks)
