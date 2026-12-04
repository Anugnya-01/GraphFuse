"""Keyword retrieval with BM25 (exact term matching)."""
from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from src.schemas import Clause, ScoredId

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "in",
    "is", "it", "its", "of", "on", "or", "that", "the", "their", "these", "this", "to",
    "was", "were", "which", "with", "shall", "what", "how", "do", "does", "under",
}
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _normalise_word_form(token: str) -> str:
    """Conservative merging of a few word forms (applied after the plural 's' is stripped).

    * Tokens containing a digit (rule numbers such as '4a', years) are never changed.
    * 'registration' -> 'register' (the only '-ration' word that is merged, so 'concentration',
      'filtration' or 'administration' keep their own tokens). 'registrations' arrives here
      already as 'registration' because the plural 's' was removed first.
    * '-ered' / '-ering' -> '-er' (registered, registering -> register), but only when the
      resulting word is at least 5 letters long. Other '-ed' / '-ing' words (recycled,
      processing ...) are deliberately left alone: this is not a general stemmer.
    """
    if any(char.isdigit() for char in token):
        return token
    if token == "registration":
        return "register"
    if token.endswith("ered") and len(token) - 2 >= 5:
        return token[:-2]
    if token.endswith("ering") and len(token) - 3 >= 5:
        return token[:-3]
    return token


def tokenize(text: str) -> list[str]:
    """Lower-case, split into words, drop stop-words, and normalise simple word forms.

    Normalisation = strip a plural 's' (existing rule), then the conservative merging in
    ``_normalise_word_form``. The same function is used for clauses and queries, so they
    always match. Rule numbers such as '4a' stay as single, unchanged tokens.
    """
    tokens = []
    for token in _TOKEN_RE.findall(text.lower()):
        if token in _STOPWORDS:
            continue
        if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
            token = token[:-1]
        tokens.append(_normalise_word_form(token))
    return tokens


class BM25Index:
    """In-memory BM25 index over clause text (rebuilt quickly from clauses.json)."""

    def __init__(self, clauses: list[Clause]) -> None:
        self._ids = [c.clause_id for c in clauses]
        corpus = [tokenize(f"{c.clause_ref} {c.search_text()}") for c in clauses]
        # BM25Okapi cannot handle an empty corpus.
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def search(self, query: str, top_k: int) -> list[ScoredId]:
        """Return up to ``top_k`` clauses with a positive BM25 score."""
        if self._bm25 is None:
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        scores = self._bm25.get_scores(query_tokens)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [ScoredId(self._ids[i], float(scores[i])) for i in ranked if scores[i] > 0]