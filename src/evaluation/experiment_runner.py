"""Runs the eight retrieval configurations over the manually verified questions.

Safeguards against fake results:
* only questions marked ``verified: true`` with a question text, gold evidence
  and key points are used;
* gold references that match no ingested clause cause the question to be
  skipped (and reported) instead of silently scoring zero;
* if no question is usable, a ``NoVerifiedQuestionsError`` is raised and no
  numbers are produced.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

from config.settings import Settings, settings as default_settings
from src.evaluation import metrics
from src.generation.answer_generator import AnswerGenerator
from src.generation.prompt_templates import build_judge_messages, format_evidence_block
from src.retrieval.hybrid_search import HybridRetriever
from src.schemas import Clause

EXPERIMENTS: dict[str, str] = {
    "exp1_vector_only": "vector",
    "exp2_bm25_only": "bm25",
    "exp3_hybrid": "hybrid",
    "exp4_hybrid_amendment": "hybrid_amendment",
    "exp5_hybrid_graph": "hybrid_graph",
    "exp6_hybrid_graph_amendment": "hybrid_graph_amendment",
    "exp7_full_graphfuse": "hybrid_graph_amendment_rerank",
    "exp8_hybrid_rerank": "hybrid_rerank",
}


class NoVerifiedQuestionsError(RuntimeError):
    """Raised when the dataset has no usable verified question."""


@dataclass
class QuestionLoadReport:
    total_entries: int = 0
    usable: int = 0
    skipped: list[tuple[str, str]] = field(default_factory=list)   # (question id, reason)


def load_evaluation_questions(path: Path, clauses: list[Clause]) -> tuple[list[dict], QuestionLoadReport]:
    """Load verified questions and drop incomplete ones, recording why."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"Evaluation file not found: {path}")
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    entries = data.get("questions", [])
    report = QuestionLoadReport(total_entries=len(entries))
    usable: list[dict] = []
    for entry in entries:
        qid = entry.get("id", "?")
        if not entry.get("verified"):
            report.skipped.append((qid, "not verified"))
        elif not str(entry.get("question", "")).strip():
            report.skipped.append((qid, "empty question"))
        elif not entry.get("gold_evidence"):
            report.skipped.append((qid, "no gold_evidence"))
        elif not [p for p in entry.get("key_points", []) if str(p).strip()]:
            report.skipped.append((qid, "no key_points"))
        elif not metrics.relevant_clause_ids(clauses, entry["gold_evidence"]):
            report.skipped.append((qid, "gold_evidence matches no ingested clause (typo or missing PDF?)"))
        else:
            usable.append(entry)
    report.usable = len(usable)
    if not usable:
        raise NoVerifiedQuestionsError(
            f"No usable verified questions in {path} ({report.total_entries} entries). "
            "Fill in and verify questions first; results are never produced from empty data."
        )
    return usable, report


def run_experiment(
    mode: str, retriever: HybridRetriever, questions: list[dict], clauses: list[Clause],
    generator: AnswerGenerator | None = None, use_llm_judge: bool = False,
    sleep_between_calls: float = 0.0, config: Settings | None = None,
) -> pd.DataFrame:
    """Evaluate one configuration; returns one row per question.

    The last column of every row, ``retrieved_clause_ids``, is the ranked list of clause ids the retriever returned
    for the question (the same list the retrieval metrics are computed from) as a JSON string, so the ranking order
    survives being saved in a CSV cell.
    """
    cfg = config or default_settings
    clauses_by_id = {c.clause_id: c for c in clauses}
    k = cfg.metric_k
    rows: list[dict] = []

    for entry in questions:
        gold = entry["gold_evidence"]
        relevant = metrics.relevant_clause_ids(clauses, gold)

        started = time.perf_counter()
        output = retriever.retrieve(entry["question"], mode=mode, top_k=max(cfg.context_top_k, k))
        retrieval_seconds = time.perf_counter() - started
        retrieved_ids = [r.clause.clause_id for r in output.results]

        row: dict = {
            "question_id": entry["id"], "question_type": entry.get("question_type", ""),
            "recall_at_5": metrics.recall_at_k(retrieved_ids, clauses_by_id, gold, k),
            "mrr": metrics.reciprocal_rank(retrieved_ids, relevant),
            "ndcg_at_5": metrics.ndcg_at_k(retrieved_ids, relevant, k),
            "retrieval_latency_s": retrieval_seconds,
        }

        if generator is not None:
            generated = generator.generate(entry["question"], output.results)
            row["total_latency_s"] = retrieval_seconds + generated.latency_seconds
            row["insufficient_evidence"] = generated.insufficient_evidence
            row["generation_error"] = generated.error or ""
            if generated.error:   # no answer -> answer metrics stay NaN, never zero
                nan = float("nan")
                row.update(answer_correctness=nan, evidence_coverage=nan,
                           citation_precision=nan, unsupported_claim_rate=nan)
            else:
                tag_text = {tag: clauses_by_id[cid].text for tag, cid in generated.evidence_map.items()}
                row["answer_correctness"] = metrics.answer_correctness(generated.answer, entry["key_points"])
                row["evidence_coverage"] = metrics.evidence_coverage(
                    generated.cited_clause_ids, clauses_by_id, gold)
                row["citation_precision"] = metrics.citation_precision(
                    generated.cited_clause_ids, relevant)
                row["unsupported_claim_rate"] = metrics.unsupported_claim_rate(generated.answer, tag_text)
                if use_llm_judge:
                    judged = metrics.judge_with_llm(
                        build_judge_messages(generated.answer, format_evidence_block(output.results),
                                             entry["key_points"]),
                        generator.complete, len(entry["key_points"]))
                    row["answer_correctness_llm"] = judged["answer_correctness"]
                    row["unsupported_claim_rate_llm"] = judged["unsupported_claim_rate"]
            if sleep_between_calls:
                time.sleep(sleep_between_calls)   # stay under Groq rate limits
        row["retrieved_clause_ids"] = json.dumps(retrieved_ids, ensure_ascii=False)   # best first; added last on purpose
        rows.append(row)
    return pd.DataFrame(rows)


def run_all_experiments(
    retriever: HybridRetriever, questions: list[dict], clauses: list[Clause],
    experiments: dict[str, str] | None = None, generator: AnswerGenerator | None = None,
    use_llm_judge: bool = False, sleep_between_calls: float = 0.0, config: Settings | None = None,
) -> dict[str, pd.DataFrame]:
    results = {}
    for name, mode in (experiments or EXPERIMENTS).items():
        results[name] = run_experiment(mode, retriever, questions, clauses, generator,
                                       use_llm_judge, sleep_between_calls, config)
    return results


def save_results(per_question: dict[str, pd.DataFrame], report: QuestionLoadReport,
                 with_generation: bool, config: Settings | None = None) -> Path:
    """Write per-question CSVs, summary.csv and run_info.json into a timestamped folder.

    Every per-question CSV keeps all columns of its DataFrame, including ``retrieved_clause_ids``; summary.csv holds
    only the numeric metrics.
    """
    cfg = config or default_settings
    folder = cfg.evaluation_results_dir / datetime.now().strftime("run_%Y%m%d_%H%M%S")
    folder.mkdir(parents=True, exist_ok=True)
    for name, frame in per_question.items():
        frame.to_csv(folder / f"per_question_{name}.csv", index=False)
    metrics.summarize(per_question).to_csv(folder / "summary.csv", index=False)
    (folder / "run_info.json").write_text(json.dumps({
        "with_generation": with_generation,
        "embedding_model": cfg.embedding_model_name, "reranker_model": cfg.reranker_model_name,
        "llm_model": cfg.groq_model if with_generation else None,
        "questions_total_entries": report.total_entries, "questions_used": report.usable,
        "questions_skipped": report.skipped,
        "note": ("Answer metrics are lexical proxies unless *_llm columns are present; "
                 "audit a sample manually."),
    }, indent=2), encoding="utf-8")
    return folder


def latest_results_folder(config: Settings | None = None) -> Path | None:
    cfg = config or default_settings
    if not cfg.evaluation_results_dir.is_dir():
        return None
    runs = sorted(p for p in cfg.evaluation_results_dir.glob("run_*") if p.is_dir())
    return runs[-1] if runs else None
