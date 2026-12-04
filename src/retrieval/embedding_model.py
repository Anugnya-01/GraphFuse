"""Sentence-Transformers wrapper that turns text into vectors.

The model is loaded lazily (only when first needed) so importing this module
is fast and unit tests can inject a lightweight fake model instead of
downloading real weights.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from config.settings import settings


class EmbeddingModelError(RuntimeError):
    """Raised when the embedding model cannot be loaded or used."""


class EmbeddingModel:
    """Encodes documents and queries into L2-normalised float32 vectors."""

    def __init__(
        self,
        model_name: str | None = None,
        query_prefix: str | None = None,
        model: Any | None = None,
    ) -> None:
        self.model_name = model_name or settings.embedding_model_name
        self.query_prefix = settings.embedding_query_prefix if query_prefix is None else query_prefix
        self._model = model  # a SentenceTransformer-like object; injected in tests

    def _load(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise EmbeddingModelError(
                    "sentence-transformers is not installed. Run: pip install -r requirements.txt"
                ) from exc
            try:
                self._model = SentenceTransformer(self.model_name)
            except Exception as exc:  # download / network / bad model name
                raise EmbeddingModelError(
                    f"Could not load embedding model '{self.model_name}'. The first run needs "
                    f"internet access to download it from Hugging Face. Details: {exc}"
                ) from exc
        return self._model

    def encode_documents(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Embed clause texts. Returns an array of shape (len(texts), dimension)."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        vectors = self._load().encode(
            texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(vectors, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        """Embed one question. Returns a 1-D vector."""
        vector = self._load().encode(
            [self.query_prefix + query], normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(vector, dtype=np.float32)[0]
