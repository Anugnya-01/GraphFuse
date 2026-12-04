"""Semantic retrieval: clause embeddings stored in ChromaDB."""
from __future__ import annotations

from pathlib import Path

import chromadb

from src.retrieval.embedding_model import EmbeddingModel
from src.schemas import Clause, ScoredId

COLLECTION_NAME = "graphfuse_clauses"
_BATCH_SIZE = 64


class VectorStore:
    """Persistent ChromaDB collection of clause embeddings (cosine similarity)."""

    def __init__(self, persist_dir: str | Path, embedder: EmbeddingModel,
                 collection_name: str = COLLECTION_NAME) -> None:
        self.embedder = embedder
        self.collection_name = collection_name
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(persist_dir))

    def _create_collection(self):
        # Chroma >= 1.0 uses `configuration`; older versions use metadata "hnsw:space".
        # We always pass embeddings ourselves, so Chroma's own embedding function is disabled.
        try:
            return self._client.get_or_create_collection(
                name=self.collection_name,
                configuration={"hnsw": {"space": "cosine"}},
                embedding_function=None,
            )
        except (TypeError, ValueError):
            return self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
                embedding_function=None,
            )

    def count(self) -> int:
        try:
            return self._client.get_collection(self.collection_name).count()
        except Exception:  # collection does not exist yet
            return 0

    def index_clauses(self, clauses: list[Clause]) -> int:
        """(Re)build the collection from scratch. Returns the number of indexed clauses."""
        try:
            self._client.delete_collection(self.collection_name)
        except Exception:
            pass  # nothing to delete on first run
        collection = self._create_collection()
        for start in range(0, len(clauses), _BATCH_SIZE):
            batch = clauses[start:start + _BATCH_SIZE]
            embeddings = self.embedder.encode_documents([c.search_text() for c in batch])
            collection.add(
                ids=[c.clause_id for c in batch],
                embeddings=embeddings.tolist(),
                documents=[c.text for c in batch],
                # Chroma metadata only accepts str / int / float / bool (no None or lists).
                metadatas=[{
                    "doc_id": c.doc_id,
                    "clause_ref": c.clause_ref,
                    "is_amendment": c.is_amendment,
                    "document_year": c.document_year if c.document_year is not None else -1,
                    "page_start": c.page_start,
                } for c in batch],
            )
        return len(clauses)

    def search(self, query: str, top_k: int) -> list[ScoredId]:
        """Return up to ``top_k`` clauses ranked by cosine similarity (higher = closer)."""
        total = self.count()
        if total == 0:
            return []
        collection = self._client.get_collection(self.collection_name)
        vector = self.embedder.encode_query(query)
        response = collection.query(
            query_embeddings=[vector.tolist()],
            n_results=min(top_k, total),
            include=["distances"],
        )
        ids = response["ids"][0]
        distances = response["distances"][0]
        # Chroma reports cosine *distance*; similarity = 1 - distance.
        return [ScoredId(clause_id, 1.0 - float(d)) for clause_id, d in zip(ids, distances)]
