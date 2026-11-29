"""ChromaDB vector storage and semantic retrieval for indexed code chunks."""

from __future__ import annotations

import logging
from pathlib import Path

import chromadb
from pydantic import BaseModel

from ai_coding_assistant.indexing.parser import CodeChunk
from ai_coding_assistant.llm.base import BaseLLMClient

logger = logging.getLogger(__name__)


class SearchResult(BaseModel):
    """A retrieved code chunk paired with its semantic relevance score."""

    file_path: str
    symbol_name: str
    chunk_type: str
    start_line: int
    end_line: int
    content: str
    score: float


class CodeVectorStore:
    """Manages local code embeddings and similarity queries in ChromaDB."""

    def __init__(
        self,
        llm_client: BaseLLMClient,
        persist_dir: Path | None = None,
        collection_name: str = "codebase_chunks",
    ) -> None:
        self._llm_client = llm_client
        self._collection_name = collection_name

        if persist_dir is None:
            self._chroma = chromadb.EphemeralClient()
        else:
            persist_dir.mkdir(parents=True, exist_ok=True)
            self._chroma = chromadb.PersistentClient(path=str(persist_dir))

        self._collection = self._chroma.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        """Return the number of indexed chunks currently stored."""
        return self._collection.count()

    def clear(self) -> None:
        """Drop and recreate the underlying ChromaDB collection."""
        self._chroma.delete_collection(name=self._collection_name)
        self._collection = self._chroma.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @staticmethod
    def _format_document_for_embedding(chunk: CodeChunk) -> str:
        """Prepend file and symbol headers to strengthen semantic retrieval."""
        return (
            f"File: {chunk.file_path}\n"
            f"Symbol: {chunk.symbol_name} ({chunk.chunk_type})\n"
            f"Lines: {chunk.start_line}-{chunk.end_line}\n\n"
            f"{chunk.content}"
        )

    def index_chunks(self, chunks: list[CodeChunk], batch_size: int = 64) -> int:
        """Embed and upsert code chunks into ChromaDB."""
        if not chunks:
            logger.info("No code chunks to index.")
            return 0

        indexed = 0
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            embedding_inputs = [self._format_document_for_embedding(c) for c in batch]
            vectors = self._llm_client.embed_texts(embedding_inputs)

            self._collection.upsert(
                ids=[c.chunk_id for c in batch],
                embeddings=vectors,
                documents=[c.content for c in batch],
                metadatas=[c.to_metadata() for c in batch],
            )
            indexed += len(batch)

        logger.info("Indexed %d chunks into collection '%s'.", indexed, self._collection_name)
        return indexed

    def search(self, query: str, top_k: int = 6) -> list[SearchResult]:
        """Retrieve the top-k most semantically relevant code chunks for a query."""
        total = self.count()
        if total == 0 or not query.strip():
            return []

        query_vectors = self._llm_client.embed_texts([query])
        if not query_vectors:
            return []

        n_results = min(top_k, total)
        raw = self._collection.query(
            query_embeddings=[query_vectors[0]],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        documents = (raw.get("documents") or [[]])[0]
        metadatas = (raw.get("metadatas") or [[]])[0]
        distances = (raw.get("distances") or [[]])[0]

        results: list[SearchResult] = []
        for doc, meta, dist in zip(documents, metadatas, distances, strict=False):
            similarity = max(0.0, 1.0 - float(dist))
            results.append(
                SearchResult(
                    file_path=str(meta.get("file_path", "unknown")),
                    symbol_name=str(meta.get("symbol_name", "unknown")),
                    chunk_type=str(meta.get("chunk_type", "block")),
                    start_line=int(meta.get("start_line", 1)),
                    end_line=int(meta.get("end_line", 1)),
                    content=str(doc),
                    score=round(similarity, 4),
                )
            )

        return results