"""Dense semantic retrieval over ChromaDB.

Dense retrieval complements BM25: it matches on meaning rather than surface
form, so "margin pressure" retrieves "increased component costs squeezed
profitability". Embeddings are produced by an injected :class:`Embedder` (the
default backend is OpenAI ``text-embedding-3-small``) and stored in a ChromaDB
collection whose metadata carries the full chunk provenance for reconstruction.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from openai import AsyncOpenAI

from herald.config import Settings
from herald.logging import get_logger
from herald.models import Chunk, RetrievalSource, ScoredChunk, SectionId

logger = get_logger(__name__)


class Embedder(ABC):
    """Turns text into embedding vectors."""

    @abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector per input text."""
        raise NotImplementedError


class OpenAIEmbedder(Embedder):
    """Embedder backed by the OpenAI embeddings API."""

    def __init__(self, settings: Settings, client: AsyncOpenAI | None = None) -> None:
        """Initialise the embedder.

        Args:
            settings: Supplies the model name and API key.
            client: Injectable async OpenAI client (created if omitted).
        """
        self._model = settings.embedding_model
        self._client = client or AsyncOpenAI(api_key=settings.openai_api_key.get_secret_value())

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts, preserving order."""
        response = await self._client.embeddings.create(model=self._model, input=texts)
        return [item.embedding for item in response.data]


def _chunk_metadata(chunk: Chunk) -> dict[str, Any]:
    """Flatten a chunk's provenance into Chroma-compatible scalar metadata."""
    return {
        "filing_accession": chunk.filing_accession,
        "ticker": chunk.ticker,
        "fiscal_year": chunk.fiscal_year,
        "section": chunk.section.value,
        "char_start": chunk.char_start,
        "char_end": chunk.char_end,
        "token_count": chunk.token_count,
    }


def _chunk_from_record(chunk_id: str, document: str, metadata: dict[str, Any]) -> Chunk:
    """Rebuild a :class:`Chunk` from a stored Chroma record."""
    return Chunk(
        id=chunk_id,
        filing_accession=str(metadata["filing_accession"]),
        ticker=str(metadata["ticker"]),
        fiscal_year=int(metadata["fiscal_year"]),
        section=SectionId(str(metadata["section"])),
        text=document,
        char_start=int(metadata["char_start"]),
        char_end=int(metadata["char_end"]),
        token_count=int(metadata["token_count"]),
    )


class DenseRetriever:
    """Embeds and retrieves chunks from a ChromaDB collection."""

    def __init__(self, collection: Any, embedder: Embedder, default_top_k: int = 20) -> None:
        """Initialise the retriever.

        Args:
            collection: A ChromaDB collection (duck-typed: ``add``/``query``).
            embedder: Embedding backend.
            default_top_k: Candidates returned when ``top_k`` is not supplied.
        """
        self._collection = collection
        self._embedder = embedder
        self._default_top_k = default_top_k

    async def index(self, chunks: list[Chunk]) -> None:
        """Embed and upsert chunks into the collection."""
        if not chunks:
            return
        embeddings = await self._embedder.embed([chunk.text for chunk in chunks])
        self._collection.add(
            ids=[chunk.id for chunk in chunks],
            embeddings=embeddings,
            documents=[chunk.text for chunk in chunks],
            metadatas=[_chunk_metadata(chunk) for chunk in chunks],
        )
        logger.info("dense.indexed", chunks=len(chunks))

    async def search(
        self, query: str, *, top_k: int | None = None, ticker: str | None = None
    ) -> list[ScoredChunk]:
        """Return the nearest chunks to a query by embedding similarity.

        Args:
            query: Natural-language query.
            top_k: Maximum candidates; defaults to the configured value.
            ticker: Optional per-company filter.
        """
        limit = top_k if top_k is not None else self._default_top_k
        query_embedding = await self._embedder.embed([query])
        where = {"ticker": ticker.upper()} if ticker is not None else None
        result = self._collection.query(
            query_embeddings=query_embedding, n_results=limit, where=where
        )
        return self._to_scored_chunks(result)

    @staticmethod
    def _to_scored_chunks(result: dict[str, Any]) -> list[ScoredChunk]:
        """Convert a Chroma query result into scored chunks."""
        ids = result.get("ids", [[]])[0]
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]
        scored: list[ScoredChunk] = []
        for chunk_id, document, metadata, distance in zip(
            ids, documents, metadatas, distances, strict=True
        ):
            scored.append(
                ScoredChunk(
                    chunk=_chunk_from_record(chunk_id, document, metadata),
                    score=1.0 / (1.0 + float(distance)),
                    source=RetrievalSource.DENSE,
                )
            )
        return scored


def create_chroma_collection(settings: Settings) -> Any:
    """Create or open the production ChromaDB collection (cosine space)."""
    import chromadb

    client = chromadb.HttpClient(host=settings.chroma_host, port=settings.chroma_port)
    return client.get_or_create_collection(
        settings.chroma_collection, metadata={"hnsw:space": "cosine"}
    )
