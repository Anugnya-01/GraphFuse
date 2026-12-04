"""Compare reranker query normalisation OFF vs ON on the verified evaluation questions (retrieval only).

Runs five configurations, in this order, over exactly the same questions and the same retriever object:

    exp3_hybrid_reference      hybrid                         normalisation OFF  (reference, no reranker)
    exp7_graphfuse_off         hybrid_graph_amendment_rerank  normalisation OFF
    exp8_rerank_baseline_off   hybrid_rerank                  normalisation OFF
    exp7_graphfuse_on          hybrid_graph_amendment_rerank  normalisation ON
    exp8_rerank_baseline_on    hybrid_rerank                  normalisation ON

Only ``Settings.rerank_query_normalisation`` differs between the OFF and ON configurations (checked and recorded
in the metadata). The setting is switched by giving the retriever a different, otherwise identical, Settings copy
(``dataclasses.replace``); nothing is written to settings.py, .env or any other project file.

No answer generation, no Groq call and no LLM judge: ``generator=None`` and ``use_llm_judge=False``.
Nothing is rebuilt: the saved clauses, vector index and knowledge graph are only loaded.

Usage (from the project root):   python scripts/compare_rerank_query_normalisation.py
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:          # lets "python scripts/..." find the config and src packages
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import settings  # noqa: E402
from src.evaluation.experiment_runner import (  # noqa: E402
    load_evaluation_questions, run_experiment, save_results,
)
from src.pipeline import create_retriever, load_clauses  # noqa: E402
from src.retrieval.hybrid_search import normalise_rerank_query  # noqa: E402

# (experiment name, retrieval mode, normalisation switched on?)
RUNS = [
    ("exp3_hybrid_reference", "hybrid", False),
    ("exp7_graphfuse_off", "hybrid_graph_amendment_rerank", False),
    ("exp8_rerank_baseline_off", "hybrid_rerank", False),
    ("exp7_graphfuse_on", "hybrid_graph_amendment_rerank", True),
    ("exp8_rerank_baseline_on", "hybrid_rerank", True),
]
RERANKED_MODES = {"hybrid_graph_amendment_rerank", "hybrid_rerank"}
SWITCH = "rerank_query_normalisation"
SUMMARY_COLUMNS = [("recall_at_5", "Recall@5"), ("mrr", "MRR"), ("ndcg_at_5", "nDCG@5"),
                   ("retrieval_latency_s", "retr. latency (s)")]


def expected_rerank_queries(mode: str, config, questions: list[dict]) -> list[str]:
    """The question text the cross-encoder should receive for each question (empty when no reranker runs)."""
    if mode not in RERANKED_MODES:
        return [""] * len(questions)
    if config.rerank_query_normalisation:
        return [normalise_rerank_query(q["question"]) for q in questions]
    return [q["question"] for q in questions]


def record_reranker_queries(retriever) -> tuple[list[str], callable]:
    """Wrap reranker.score so the query it really receives is recorded. Returns (record, restore_function)."""
    seen: list[str] = []
    original = retriever.reranker.score

    def spy(query, *args, **kwargs):
        seen.append(query)
        return original(query, *args, **kwargs)

    retriever.reranker.score = spy

    def restore() -> None:
        retriever.reranker.score = original
    return seen, restore


def print_summary(frames: dict, flags: dict[str, bool]) -> None:
    header = f"{'experiment':<26}{'norm':<6}" + "".join(f"{label:>18}" for _, label in SUMMARY_COLUMNS)
    print(header)
    print("-" * len(header))
    for name, frame in frames.items():
        cells = []
        for column, _ in SUMMARY_COLUMNS:
            cells.append(f"{frame[column].astype(float).mean():>18.4f}" if column in frame else f"{'n/a':>18}")
        print(f"{name:<26}{'ON' if flags[name] else 'OFF':<6}" + "".join(cells))


def main() -> None:
    cfg_off = replace(settings, rerank_query_normalisation=False)
    cfg_on = replace(settings, rerank_query_normalisation=True)

    # Guard: the two configurations may differ ONLY in the switch.
    others_off = {k: v for k, v in asdict(cfg_off).items() if k != SWITCH}
    others_on = {k: v for k, v in asdict(cfg_on).items() if k != SWITCH}
    if others_off != others_on or cfg_off.rerank_query_normalisation or not cfg_on.rerank_query_normalisation:
        raise SystemExit("The OFF/ON configurations differ in more than the normalisation switch. Aborting.")

    clauses = load_clauses(cfg_off)
    questions, report = load_evaluation_questions(cfg_off.evaluation_questions_path, clauses)
    if not questions:
        raise SystemExit("No usable evaluation questions were returned by load_evaluation_questions.")
    question_ids = [q["id"] for q in questions]
    print(f"Using {len(questions)} verified, usable questions: {question_ids[0]} ... {question_ids[-1]}")

    retriever = create_retriever(cfg_off)          # one retriever, reused for every run (loads, never rebuilds)
    frames: dict = {}
    flags: dict[str, bool] = {}
    try:
        for name, mode, normalise in RUNS:
            config = cfg_on if normalise else cfg_off
            retriever.settings = config            # the retriever reads the switch from its own settings
            assert retriever.settings.rerank_query_normalisation is normalise

            seen, restore = record_reranker_queries(retriever) if mode in RERANKED_MODES else ([], lambda: None)
            try:
                frame = run_experiment(
                    mode, retriever, questions, clauses,
                    generator=None, use_llm_judge=False, sleep_between_calls=0.0, config=config,
                )
            finally:
                restore()

            if len(frame) != len(questions):
                raise SystemExit(f"{name}: {len(frame)} result rows for {len(questions)} questions. Aborting.")
            expected = expected_rerank_queries(mode, config, questions)
            frame = frame.copy()
            frame["rerank_query"] = expected       # existing metrics and retrieved_clause_ids are left untouched
            if mode in RERANKED_MODES and seen != expected:
                print(f"WARNING {name}: the queries the cross-encoder received do not match the 'rerank_query' "
                      f"column ({len(seen)} calls recorded for {len(expected)} questions). Check before trusting it.")
            frames[name] = frame
            flags[name] = normalise
            print(f"finished {name} (mode={mode}, normalisation={'ON' if normalise else 'OFF'})")
    finally:
        retriever.settings = cfg_off               # leave the retriever as it was created

    output_dir = Path(save_results(frames, report, with_generation=False, config=cfg_off))

    changed = sum(1 for q in questions if normalise_rerank_query(q["question"]) != q["question"])
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "experiments": [{"name": name, "mode": mode, "rerank_query_normalisation": normalise}
                        for name, mode, normalise in RUNS],
        "question_ids": question_ids,
        "n_questions": len(questions),
        "n_questions_whose_rerank_query_changes_when_normalisation_is_on": changed,
        "embedding_model": cfg_off.embedding_model_name,
        "reranker_model": cfg_off.reranker_model_name,
        "generation_enabled": False,
        "llm_judge_enabled": False,
        "only_the_normalisation_switch_differs_between_off_and_on": True,
    }
    (output_dir / "comparison_metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str), encoding="utf-8")

    print(f"\nResults folder: {output_dir}")
    print(f"Questions whose cross-encoder query changes when normalisation is ON: {changed} of {len(questions)}\n")
    print_summary(frames, flags)


if __name__ == "__main__":
    main()
