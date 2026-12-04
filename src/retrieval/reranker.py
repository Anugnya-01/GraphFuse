"""Cross-Encoder reranking: scores (question, clause) pairs jointly.

A cross-encoder reads the question and the clause *together*, which is slower
but more accurate than comparing two separate embeddings. We only use it on the
small candidate pool, never on the whole corpus.
"""
from __future__ import annotations

from typing import Any

from config.settings import settings
from src.schemas import Clause


class RerankerError(RuntimeError):
    """Raised when the cross-encoder cannot be loaded."""


class CrossEncoderReranker:
    def __init__(self, model_name: str | None = None, model: Any | None = None) -> None:
        self.model_name = model_name or settings.reranker_model_name
        self._model = model  # CrossEncoder-like object with .predict(pairs); injected in tests

    def _load(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise RerankerError(
                    "sentence-transformers is not installed. Run: pip install -r requirements.txt"
                ) from exc
            try:
                self._model = CrossEncoder(self.model_name)
            except Exception as exc:
                raise RerankerError(
                    f"Could not load cross-encoder '{self.model_name}'. The first run needs "
                    f"internet access to download it. Details: {exc}"
                ) from exc
        return self._model

    def score(self, query: str, clauses: list[Clause]) -> list[float]:
        """Relevance score per clause (higher = more relevant; not a probability)."""
        if not clauses:
            return []
        pairs = [(query, f"{c.clause_ref}. {c.search_text()}") for c in clauses]
        scores = self._load().predict(pairs)
        return [float(s) for s in scores]

    def rerank(self, query: str, clauses: list[Clause], top_k: int | None = None
               ) -> list[tuple[Clause, float]]:
        """Return (clause, score) pairs sorted from most to least relevant."""
        scores = self.score(query, clauses)
        ranked = sorted(zip(clauses, scores), key=lambda pair: pair[1], reverse=True)
        return ranked[:top_k] if top_k else ranked
