"""Evaluation metrics.

Retrieval metrics (Recall@k, MRR, nDCG@k) are exact once you provide manually
verified gold evidence. The answer-level metrics have two flavours:

* a cheap, deterministic **lexical proxy** (word overlap) - good for fast
  iteration, but only an approximation;
* an optional **LLM judge** (``judge_with_llm``) - closer to human judgement,
  but it can make mistakes too. For a research paper, manually audit a sample
  of both and report that audit.

Gold evidence format (see data/evaluation/evaluation_questions.json)::

    {"doc_id": "ewaste_rules_2022", "clause_ref": "Rule 5(1)"}

A clause matches when its reference equals ``clause_ref`` or is nested below it
("Rule 5" matches "Rule 5(1)(a)" but not "Rule 50"). ``doc_id`` is optional.
"""
from __future__ import annotations

import json
import math
import re
from typing import Callable

import numpy as np
import pandas as pd

from src.schemas import Clause

# Proxy thresholds: simple defaults, NOT calibrated against human labels.
CLAIM_SUPPORT_THRESHOLD = 0.5   # share of a claim's words that must appear in cited evidence
KEY_POINT_THRESHOLD = 0.6       # share of a key point's words that must appear in the answer

_WORD = re.compile(r"[a-z0-9]+")
_STOP = {
    "the", "and", "for", "that", "with", "this", "from", "shall", "are", "any", "such", "has",
    "have", "which", "their", "its", "must", "will", "may", "under", "also", "into", "been",
}
_CITATION_TAG = re.compile(r"\[E\d+(?:\s*,\s*E\d+)*\]")


def content_tokens(text: str) -> set[str]:
    return {t for t in _WORD.findall(text.lower()) if len(t) >= 3 and t not in _STOP}


# ---------------------------------------------------------------------------
# Gold matching
# ---------------------------------------------------------------------------
def clause_matches_gold(clause: Clause, gold: dict) -> bool:
    ref = gold.get("clause_ref")
    if not ref:
        return False
    if gold.get("doc_id") and clause.doc_id != gold["doc_id"]:
        return False
    return (clause.clause_ref == ref or clause.clause_ref.startswith(ref + "(")
            or clause.clause_ref.startswith(ref + " "))


def relevant_clause_ids(clauses: list[Clause], gold_list: list[dict]) -> set[str]:
    """All corpus clauses that match at least one gold entry."""
    return {c.clause_id for c in clauses if any(clause_matches_gold(c, g) for g in gold_list)}


def _covered_gold_count(clause_ids: list[str], clauses_by_id: dict[str, Clause],
                        gold_list: list[dict]) -> int:
    clauses = [clauses_by_id[cid] for cid in clause_ids if cid in clauses_by_id]
    return sum(1 for gold in gold_list if any(clause_matches_gold(c, gold) for c in clauses))


# ---------------------------------------------------------------------------
# Retrieval metrics
# ---------------------------------------------------------------------------
def recall_at_k(retrieved_ids: list[str], clauses_by_id: dict[str, Clause],
                gold_list: list[dict], k: int = 5) -> float:
    """Share of gold evidence entries found among the top-k retrieved clauses."""
    if not gold_list:
        return float("nan")
    return _covered_gold_count(retrieved_ids[:k], clauses_by_id, gold_list) / len(gold_list)


def reciprocal_rank(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    """1 / rank of the first relevant clause (0 if none was retrieved)."""
    for rank, clause_id in enumerate(retrieved_ids, start=1):
        if clause_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int = 5) -> float:
    """Binary-relevance nDCG@k. The ideal ranking holds min(k, #relevant) relevant clauses."""
    if not relevant_ids:
        return float("nan")
    dcg = sum(1.0 / math.log2(rank + 1)
              for rank, cid in enumerate(retrieved_ids[:k], start=1) if cid in relevant_ids)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(k, len(relevant_ids)) + 1))
    return dcg / ideal


# ---------------------------------------------------------------------------
# Answer-level metrics
# ---------------------------------------------------------------------------
def evidence_coverage(cited_clause_ids: list[str], clauses_by_id: dict[str, Clause],
                      gold_list: list[dict]) -> float:
    """Share of gold evidence entries that the answer actually cites."""
    if not gold_list:
        return float("nan")
    return _covered_gold_count(cited_clause_ids, clauses_by_id, gold_list) / len(gold_list)


def citation_precision(cited_clause_ids: list[str], relevant_ids: set[str]) -> float:
    """Share of cited clauses that are gold-relevant. NaN if the answer cites nothing."""
    if not cited_clause_ids:
        return float("nan")
    return sum(1 for cid in cited_clause_ids if cid in relevant_ids) / len(cited_clause_ids)


def split_claims(answer: str) -> list[str]:
    """Split an answer into sentence-like claims (very short fragments are ignored)."""
    pieces = re.split(r"(?<=[.!?;])\s+|\n+", answer)
    claims = []
    for piece in pieces:
        piece = re.sub(r"^[\s\-*•#\d.)]+", "", piece).strip()
        if len(content_tokens(_CITATION_TAG.sub("", piece))) >= 4:
            claims.append(piece)
    return claims


def unsupported_claim_rate(answer: str, evidence_text_by_tag: dict[str, str]) -> float:
    """Proxy: share of claims with no valid citation or low word overlap with what they cite.

    ``evidence_text_by_tag`` maps "E1" -> clause text for the evidence given to the LLM.
    Returns NaN if the answer contains no checkable claims (e.g. a refusal).
    """
    if answer.upper().startswith("INSUFFICIENT_EVIDENCE"):
        return float("nan")
    claims = split_claims(answer)
    if not claims:
        return float("nan")
    unsupported = 0
    for claim in claims:
        tags = [t for group in re.findall(r"\[(E\d+(?:\s*,\s*E\d+)*)\]", claim)
                for t in re.findall(r"E\d+", group)]
        valid = [t for t in tags if t in evidence_text_by_tag]
        if not valid:
            unsupported += 1
            continue
        claim_words = content_tokens(_CITATION_TAG.sub("", claim))
        evidence_words = set().union(*(content_tokens(evidence_text_by_tag[t]) for t in valid))
        overlap = len(claim_words & evidence_words) / max(len(claim_words), 1)
        if overlap < CLAIM_SUPPORT_THRESHOLD:
            unsupported += 1
    return unsupported / len(claims)


def answer_correctness(answer: str, key_points: list[str]) -> float:
    """Proxy: share of manually written key points whose words appear in the answer."""
    key_points = [p for p in key_points if p.strip()]
    if not key_points:
        return float("nan")
    answer_words = content_tokens(answer)
    covered = 0
    for point in key_points:
        words = content_tokens(point)
        if words and len(words & answer_words) / len(words) >= KEY_POINT_THRESHOLD:
            covered += 1
    return covered / len(key_points)


# ---------------------------------------------------------------------------
# Optional LLM judge
# ---------------------------------------------------------------------------
def judge_with_llm(messages: list[dict[str, str]], llm_call: Callable[[list[dict[str, str]]], str],
                   n_key_points: int) -> dict[str, float]:
    """Ask an LLM to grade key-point coverage and unsupported claims.

    Returns ``{"answer_correctness": x, "unsupported_claim_rate": y}`` (NaN on bad output).
    """
    nan = {"answer_correctness": float("nan"), "unsupported_claim_rate": float("nan")}
    try:
        raw = llm_call(messages)
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        data = json.loads(match.group(0)) if match else {}
        covered = data.get("key_points_covered", [])
        total = float(data.get("claims_total", 0))
        unsupported = float(data.get("claims_unsupported", 0))
        if not isinstance(covered, list) or len(covered) != n_key_points or total <= 0:
            return nan
        return {
            "answer_correctness": sum(bool(c) for c in covered) / n_key_points,
            "unsupported_claim_rate": min(max(unsupported / total, 0.0), 1.0),
        }
    except Exception:
        return nan


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def bootstrap_ci(values: list[float], n_resamples: int = 1000, seed: int = 42) -> tuple[float, float]:
    """95% bootstrap confidence interval of the mean (ignores NaN values).

    All ``n_resamples`` bootstrap samples are drawn at once with a seeded NumPy generator (so the result is
    reproducible) and their means are computed in one vectorised step.
    """
    clean = np.array([v for v in values if not (isinstance(v, float) and math.isnan(v))], dtype=float)
    if len(clean) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(clean), size=(n_resamples, len(clean)))   # each row = one resample (with replacement)
    means = clean[indices].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


METRIC_COLUMNS = [
    "recall_at_5", "mrr", "ndcg_at_5", "answer_correctness", "evidence_coverage",
    "citation_precision", "unsupported_claim_rate", "retrieval_latency_s", "total_latency_s",
]


def summarize(per_question: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per experiment: mean of every metric (NaN-skipping) and its 95% CI."""
    rows = []
    for experiment, frame in per_question.items():
        row: dict[str, object] = {"experiment": experiment, "n_questions": len(frame)}
        for column in METRIC_COLUMNS:
            if column not in frame:
                continue
            values = frame[column].astype(float).tolist()
            row[column] = float(np.nanmean(values)) if not all(math.isnan(v) for v in values) else float("nan")
            low, high = bootstrap_ci(values)
            row[f"{column}_ci_low"], row[f"{column}_ci_high"] = low, high
        rows.append(row)
    return pd.DataFrame(rows)