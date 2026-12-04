"""Step 3: run the eight retrieval experiments on the verified evaluation questions.

Usage:
    python scripts/run_experiments.py                      # retrieval metrics only (no API key needed)
    python scripts/run_experiments.py --with-generation    # also generate answers with Groq
    python scripts/run_experiments.py --with-generation --llm-judge --sleep 2
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from config.settings import settings  # noqa: E402
from src.evaluation import metrics  # noqa: E402
from src.evaluation.experiment_runner import (  # noqa: E402
    NoVerifiedQuestionsError, load_evaluation_questions, run_all_experiments, save_results,
)
from src.generation.answer_generator import AnswerGenerator, MissingAPIKeyError  # noqa: E402
from src.pipeline import create_retriever, load_clauses  # noqa: E402
from src.retrieval.embedding_model import EmbeddingModelError  # noqa: E402
from src.retrieval.reranker import RerankerError  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run GraphFuse research experiments.")
    parser.add_argument("--with-generation", action="store_true", help="generate answers with Groq")
    parser.add_argument("--llm-judge", action="store_true", help="also grade answers with an LLM judge")
    parser.add_argument("--sleep", type=float, default=0.0, help="seconds to wait between API calls")
    args = parser.parse_args()

    try:
        clauses = load_clauses()
        questions, report = load_evaluation_questions(settings.evaluation_questions_path, clauses)
        generator = AnswerGenerator() if args.with_generation else None
        retriever = create_retriever()
        if retriever.graph is None:
            print("[ERROR] Knowledge graph missing. Run scripts/build_knowledge_graph.py first.")
            return 1
    except (FileNotFoundError, NoVerifiedQuestionsError, MissingAPIKeyError, RuntimeError) as exc:
        print(f"[ERROR] {exc}")
        return 1

    print(f"Using {report.usable} of {report.total_entries} questions.")
    for qid, reason in report.skipped:
        print(f"  skipped {qid}: {reason}")

    try:
        per_question = run_all_experiments(
            retriever, questions, clauses, generator=generator,
            use_llm_judge=args.llm_judge, sleep_between_calls=args.sleep,
        )
    except (EmbeddingModelError, RerankerError) as exc:
        print(f"[ERROR] {exc}")
        return 2

    folder = save_results(per_question, report, with_generation=args.with_generation)
    summary = metrics.summarize(per_question)
    show = ["experiment", "n_questions"] + [c for c in metrics.METRIC_COLUMNS if c in summary]
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(summary[show].round(3).to_string(index=False))
    print(f"Saved to {folder}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
