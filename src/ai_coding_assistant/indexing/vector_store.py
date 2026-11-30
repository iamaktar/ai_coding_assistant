"""ChromaDB-backed vector store for indexed code chunks."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.errors import NotFoundError

from ai_coding_assistant.indexing.parser import CodeChunk
from ai_coding_assistant.llm.base import BaseLLMClient

logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    """A code chunk returned from semantic similarity search."""

    chunk_id: str
    file_path: str
    start_line: int
    end_line: int
    symbol_name: str
    chunk_type: str
    content: str
    distance: float


class CodeVectorStore:
    """Persistent ChromaDB vector store for repository code chunks."""

    DEFAULT_COLLECTION_NAME: str = "code_chunks"

    def __init__(
        self,
        persist_dir: Path,
        llm_client: BaseLLMClient,
        collection_name: str = DEFAULT_COLLECTION_NAME,
    ) -> None:
        self.persist_dir = Path(persist_dir).expanduser().resolve()
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.llm_client = llm_client
        self.collection_name = collection_name

        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection = self._get_or_create_collection()

    def _get_or_create_collection(self):
        """Fetch or create the ChromaDB collection using cosine distance."""
        return self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def refresh_collection(self) -> None:
        """Re-acquire or recreate the collection if the cached reference goes stale."""
        self._collection = self._get_or_create_collection()

    def count(self) -> int:
        """Return the number of stored code chunks, recovering from NotFoundError."""
        try:
            return int(self._collection.count())
        except NotFoundError:
            logger.warning(
                "ChromaDB collection '%s' not found; recreating handle.",
                self.collection_name,
            )
            self.refresh_collection()
            return int(self._collection.count())

    def clear(self) -> None:
        """Delete and recreate the collection so old chunks do not linger."""
        try:
            self._client.delete_collection(name=self.collection_name)
        except NotFoundError:
            pass
        self.refresh_collection()

    def index_chunks(self, chunks: list[CodeChunk], clear_existing: bool = True) -> int:
        """Embed and upsert code chunks into ChromaDB."""
        if clear_existing:
            self.clear()
        else:
            self.refresh_collection()

        if not chunks:
            return 0

        texts = [c.content for c in chunks]
        embeddings = self.llm_client.embed_texts(texts)

        ids = [c.chunk_id for c in chunks]
        metadatas = [
            {
                "file_path": c.file_path,
                "start_line": c.start_line,
                "end_line": c.end_line,
                "symbol_name": c.symbol_name,
                "chunk_type": c.chunk_type,
            }
            for c in chunks
        ]

        try:
            self._collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
            )
        except NotFoundError:
            self.refresh_collection()
            self._collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
            )

        return len(chunks)

    def query(self, query_text: str, top_k: int = 6) -> list[RetrievedChunk]:
        """Retrieve the top-K code chunks most similar to query_text."""
        if not query_text.strip() or self.count() == 0:
            return []

        query_embeddings = self.llm_client.embed_texts([query_text])
        if not query_embeddings:
            return []

        try:
            results = self._collection.query(
                query_embeddings=query_embeddings,
                n_results=top_k,
                include=["documents", "metadatas", "distances"],
            )
        except NotFoundError:
            self.refresh_collection()
            if self.count() == 0:
                return []
            results = self._collection.query(
                query_embeddings=query_embeddings,
                n_results=top_k,
                include=["documents", "metadatas", "distances"],
            )

        ids_list = results.get("ids") or [[]]
        docs_list = results.get("documents") or [[]]
        metas_list = results.get("metadatas") or [[]]
        dists_list = results.get("distances") or [[]]

        retrieved: list[RetrievedChunk] = []
        for idx, chunk_id in enumerate(ids_list[0]):
            meta = metas_list[0][idx] if idx < len(metas_list[0]) else {}
            doc = docs_list[0][idx] if idx < len(docs_list[0]) else ""
            dist = float(dists_list[0][idx]) if idx < len(dists_list[0]) else 0.0

            retrieved.append(
                RetrievedChunk(
                    chunk_id=str(chunk_id),
                    file_path=str(meta.get("file_path", "")),
                    start_line=int(meta.get("start_line", 0)),
                    end_line=int(meta.get("end_line", 0)),
                    symbol_name=str(meta.get("symbol_name", "")),
                    chunk_type=str(meta.get("chunk_type", "")),
                    content=str(doc),
                    distance=dist,
                )
            )

        return retrieved