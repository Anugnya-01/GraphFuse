"""Diagnostic: what do graph expansion and amendment awareness add BEFORE cross-encoder reranking?

Four retrieval configurations, all with reranking switched off, are run on the 30 verified questions (Q001-Q030):

    hybrid                    vector + BM25                       (no graph, no amendment)
    hybrid_amendment          vector + BM25 + amendment awareness (no graph)
    hybrid_graph              vector + BM25 + graph expansion     (no amendment)
    hybrid_graph_amendment    vector + BM25 + graph + amendment

These are exactly the existing presets of the same names in hybrid_search.MODE_PRESETS (the script checks that), and
they are run through the existing HybridRetriever.retrieve(). Nothing in the retrieval logic, the metrics, the graph,
the vector index or any existing file is changed, and the cross-encoder is never built, loaded or called: the retriever
is given a tripwire object in place of the reranker, and the run is rejected if the tripwire is ever touched.

One retrieval per question per configuration (4 x 30 = 120 calls). Each call asks for a very large top_k. In
hybrid_search.py top_k only truncates the final list, so the call returns the WHOLE candidate pool, already ranked by
the retriever's own (non-reranked) final score. Recall@5 and Recall@8 are prefixes of that same list.

Definitions
    candidate pool      every clause the configuration returned for the question (first-stage vector/BM25 fusion
                        candidates, plus the clauses graph expansion and/or amendment awareness added). The pool of
                        "hybrid" is what the E8 reranker sees; the pool of "hybrid_graph_amendment" is what the E7
                        reranker sees (the pool is built before the reranking step).
    Recall@k            the project's own metrics.recall_at_k: the share of gold evidence ENTRIES covered by the top-k.
    pool recall         the same function applied to the whole pool (is the gold evidence reachable at all?).
    MRR@8, nDCG@5       the project's metrics.reciprocal_rank (top-8 list) and metrics.ndcg_at_k (secondary metrics).
    added vs hybrid     clauses in a configuration's pool that are not in the hybrid pool.
    gold introduced     gold clauses among the clauses a configuration adds relative to another pool.

Provenance and scores are copied from what the retriever returns for each clause (its ``sources``, ``component_scores``
and ``notes``). Nothing is inferred: if a value is not exposed its cell stays empty.

Usage (from the GraphFuse folder):
    python scripts/diagnose_graph_prerank_contribution.py

Output: a NEW folder data/evaluation/results/diagnostic_graph_prerank_<YYYYMMDD_HHMMSS>/ (the name does not start with
"run_", so the experiment tools that look for the latest "run_*" folder ignore it). An existing folder is never reused
or overwritten.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config.settings import settings  # noqa: E402
from src.evaluation import metrics  # noqa: E402
from src.evaluation.experiment_runner import NoVerifiedQuestionsError, load_evaluation_questions  # noqa: E402
from src.pipeline import create_retriever, load_clauses  # noqa: E402
from src.retrieval.embedding_model import EmbeddingModelError  # noqa: E402
from src.retrieval.hybrid_search import MODE_PRESETS, RetrievalConfig  # noqa: E402

K_PRIMARY, K_WIDE = 5, 8                 # Recall@5 and Recall@8 (the project's metric_k and context_top_k)
POOL_TOP_K = 10_000                      # larger than any candidate pool, so the call returns the whole pool
EXPECTED_QUESTION_IDS = [f"Q{n:03d}" for n in range(1, 31)]
FOLDER_PREFIX = "diagnostic_graph_prerank_"
BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 42

# (id, flags). The id is also the name of the existing preset that must have exactly these flags.
CONFIGS: list[tuple[str, RetrievalConfig]] = [
    ("hybrid", RetrievalConfig(use_vector=True, use_bm25=True, use_graph=False, use_amendment=False, use_rerank=False)),
    ("hybrid_amendment", RetrievalConfig(use_vector=True, use_bm25=True, use_graph=False, use_amendment=True, use_rerank=False)),
    ("hybrid_graph", RetrievalConfig(use_vector=True, use_bm25=True, use_graph=True, use_amendment=False, use_rerank=False)),
    ("hybrid_graph_amendment", RetrievalConfig(use_vector=True, use_bm25=True, use_graph=True, use_amendment=True, use_rerank=False)),
]
CONFIG_IDS = [cid for cid, _ in CONFIGS]

# (A, B, kind, meaning): every comparison is "A minus B". The two primary rows answer the question asked:
# what does graph expansion alone add compared with the hybrid baseline and compared with hybrid + amendment?
PAIRS: list[tuple[str, str, str, str]] = [
    ("hybrid_graph", "hybrid", "primary", "graph only vs the hybrid baseline"),
    ("hybrid_graph", "hybrid_amendment", "primary", "graph only vs hybrid + amendment"),
    ("hybrid_graph_amendment", "hybrid_amendment", "secondary", "graph's marginal contribution when amendment is already on"),
    ("hybrid_amendment", "hybrid", "secondary", "amendment only vs the hybrid baseline"),
    ("hybrid_graph_amendment", "hybrid_graph", "secondary", "amendment's marginal contribution when graph is on"),
    ("hybrid_graph_amendment", "hybrid", "secondary", "graph + amendment vs the hybrid baseline"),
]
METRIC_NAMES = ["recall_at_5", "recall_at_8", "pool_recall", "mrr_at_8", "ndcg_at_5"]


class CrossEncoderMustNotRun:
    """Stands in for the reranker. The configurations used here never rerank, so score() must never be called."""

    calls = 0

    def score(self, *args, **kwargs):
        CrossEncoderMustNotRun.calls += 1
        raise AssertionError("The cross-encoder must not run in this diagnostic.")


# ------------------------------------------------------------------------------------------------ small helpers
def js(value) -> str:
    return json.dumps(value, ensure_ascii=False)


def sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def vector_db_fingerprint() -> dict:
    """SHA-256 and size of every file in the vector database folder, keyed by its path relative to that folder.

    A file that cannot be read (for example because ChromaDB has it locked) is recorded with sha256 None and the
    error, so that it is reported as "could not be verified" and never as "unchanged".
    """
    db = Path(settings.vector_db_dir)
    result: dict = {"directory": str(db), "exists": db.is_dir(), "files": {}}
    if db.is_dir():
        for path in sorted(p for p in db.rglob("*") if p.is_file()):
            relative = path.relative_to(db).as_posix()
            try:
                result["files"][relative] = {"sha256": sha256(path), "bytes": path.stat().st_size}
            except OSError as exc:
                result["files"][relative] = {"sha256": None, "bytes": None, "error": f"{type(exc).__name__}: {exc}"}
    result["n_files"] = len(result["files"])
    return result


def input_fingerprint() -> dict:
    """Hashes of the input files, taken before and after the run to show whether anything was changed."""
    return {"clauses_json": sha256(settings.clauses_path), "knowledge_graph_json": sha256(settings.graph_path),
            "evaluation_questions_json": sha256(settings.evaluation_questions_path),
            "vector_db": vector_db_fingerprint()}


def compare_vector_db(before: dict, after: dict) -> dict:
    """What happened to the vector database files between two fingerprints. Content (SHA-256) decides; sizes alone
    are never used to claim that a file is unchanged."""
    files_before, files_after = before["files"], after["files"]
    added = sorted(set(files_after) - set(files_before))
    removed = sorted(set(files_before) - set(files_after))
    modified, unverifiable, identical = [], [], 0
    for relative in sorted(set(files_before) & set(files_after)):
        hash_before, hash_after = files_before[relative]["sha256"], files_after[relative]["sha256"]
        if hash_before is None or hash_after is None:
            unverifiable.append({"path": relative, "before": files_before[relative].get("error"),
                                 "after": files_after[relative].get("error")})
        elif hash_before != hash_after:
            modified.append(relative)
        else:
            identical += 1
    if not before["exists"] and not after["exists"]:
        verdict, text = "no_vector_db_folder", "No vector database folder was found, so there was nothing to compare."
    elif before["exists"] != after["exists"] or added or removed or modified:
        verdict = "changed"
        text = ("The vector database folder CHANGED during this run (ChromaDB may modify its own files when it is opened "
                "or read; this script writes no index). See the file lists.")
    elif unverifiable:
        verdict = "not_fully_verified"
        text = "Some vector database files could not be hashed, so it is NOT verified that the database is unchanged."
    else:
        verdict = "identical"
        text = "The SHA-256 of every vector database file is identical before and after the run."
    return {"verdict": verdict, "verdict_text": text,
            "method": "SHA-256 of every file (path relative to the vector database folder), taken before the retriever "
                      "was created and again after the results were written; file sizes alone are not used",
            "files_before": before["n_files"], "files_after": after["n_files"], "identical_files": identical,
            "modified_files": modified, "added_files": added, "removed_files": removed, "unverifiable_files": unverifiable}


def make_output_folder(results_dir: Path, stamp: str) -> Path:
    """Create a NEW folder. If it already exists this raises FileExistsError instead of reusing it."""
    folder = Path(results_dir) / f"{FOLDER_PREFIX}{stamp}"
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    folder.mkdir(exist_ok=False)
    return folder


def paired_bootstrap(a: list[float], b: list[float]) -> tuple[float, float, float]:
    """Mean of the per-question differences a - b and its 95% bootstrap interval (resampling questions)."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    means = diff[rng.integers(0, len(diff), size=(BOOTSTRAP_SAMPLES, len(diff)))].mean(axis=1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def mean_ci(values: list[float]) -> tuple[float, float, float]:
    low, high = metrics.bootstrap_ci(values)          # the project's own function (95% CI of the mean)
    return float(np.mean(values)), low, high


# ------------------------------------------------------------------------------------------------ one retrieval run
def evaluate_run(question: dict, config_id: str, output, seconds: float, clauses: list, clauses_by_id: dict) -> dict:
    gold = question["gold_evidence"]
    relevant = metrics.relevant_clause_ids(clauses, gold)
    ranked = [r.clause.clause_id for r in output.results]                       # the whole pool, best first
    return {
        "question_id": question["id"], "question_type": question.get("question_type", ""), "config": config_id,
        "gold_evidence": gold, "relevant": relevant, "ranked": ranked, "results": output.results,
        "warnings": list(output.warnings), "timings": dict(output.timings), "retrieval_seconds": seconds,
        "gold_entries": [{"doc_id": g.get("doc_id"), "clause_ref": g.get("clause_ref"),
                          "clause_ids": sorted(c.clause_id for c in clauses if metrics.clause_matches_gold(c, g))}
                         for g in gold],
        "recall_at_5": metrics.recall_at_k(ranked, clauses_by_id, gold, K_PRIMARY),
        "recall_at_8": metrics.recall_at_k(ranked, clauses_by_id, gold, K_WIDE),
        "pool_recall": metrics.recall_at_k(ranked, clauses_by_id, gold, max(len(ranked), 1)),
        "mrr_at_8": metrics.reciprocal_rank(ranked[:K_WIDE], relevant),
        "ndcg_at_5": metrics.ndcg_at_k(ranked, relevant, K_PRIMARY),
        "first_gold_rank": next((i for i, cid in enumerate(ranked, start=1) if cid in relevant), None),
    }


def gold_in(run: dict, k: int | None = None) -> list[str]:
    ids = run["ranked"] if k is None else run["ranked"][:k]
    return [cid for cid in ids if cid in run["relevant"]]


# ------------------------------------------------------------------------------------------------ tables
def ranked_list_rows(runs: dict, questions: list[dict]) -> list[dict]:
    rows = []
    for q in questions:
        hybrid_pool = set(runs[(q["id"], "hybrid")]["ranked"])
        for cid in CONFIG_IDS:
            run = runs[(q["id"], cid)]
            added = [c for c in run["ranked"] if c not in hybrid_pool]
            rows.append({
                "question_id": q["id"], "question_type": run["question_type"], "config": cid,
                "question": q["question"],
                "gold_evidence": js(run["gold_evidence"]), "gold_entries": js(run["gold_entries"]),
                "gold_clause_ids": js(sorted(run["relevant"])),
                "top8_clause_ids": js(run["ranked"][:K_WIDE]), "pool_clause_ids": js(run["ranked"]),
                "pool_size": len(run["ranked"]),
                "recall_at_5": run["recall_at_5"], "recall_at_8": run["recall_at_8"], "pool_recall": run["pool_recall"],
                "mrr_at_8": run["mrr_at_8"], "ndcg_at_5": run["ndcg_at_5"],
                "first_gold_rank_in_pool": run["first_gold_rank"],
                "gold_clauses_in_top5": js(gold_in(run, K_PRIMARY)), "gold_clauses_in_top8": js(gold_in(run, K_WIDE)),
                "gold_clauses_in_pool": js(gold_in(run)),
                "added_vs_hybrid_clause_ids": js(added),
                "gold_added_vs_hybrid_clause_ids": js([c for c in added if c in run["relevant"]]),
                "retrieval_seconds": run["retrieval_seconds"], "warnings": js(run["warnings"]),
            })
    return rows


def comparison_rows(runs: dict, questions: list[dict]) -> list[dict]:
    rows = []
    for q in questions:
        qid, hybrid = q["id"], runs[(q["id"], "hybrid")]
        row = {"question_id": qid, "question_type": hybrid["question_type"], "n_gold_entries": len(hybrid["gold_evidence"]),
               "n_gold_clauses": len(hybrid["relevant"]), "gold_clause_ids": js(sorted(hybrid["relevant"]))}
        for cid in CONFIG_IDS:
            run = runs[(qid, cid)]
            added = [c for c in run["ranked"] if c not in set(hybrid["ranked"])]
            for name in METRIC_NAMES:
                row[f"{cid}__{name}"] = run[name]
            row[f"{cid}__pool_size"] = len(run["ranked"])
            row[f"{cid}__n_added_vs_hybrid"] = len(added)
            row[f"{cid}__gold_added_vs_hybrid"] = js([c for c in added if c in run["relevant"]])
            row[f"{cid}__top8_same_as_hybrid"] = run["ranked"][:K_WIDE] == hybrid["ranked"][:K_WIDE]
            row[f"{cid}__top8_set_same_as_hybrid"] = set(run["ranked"][:K_WIDE]) == set(hybrid["ranked"][:K_WIDE])
        for a, b, _, _ in PAIRS:
            ra, rb = runs[(qid, a)], runs[(qid, b)]
            row[f"{a}__minus__{b}__delta_recall_at_5"] = ra["recall_at_5"] - rb["recall_at_5"]
            row[f"{a}__minus__{b}__delta_recall_at_8"] = ra["recall_at_8"] - rb["recall_at_8"]
            row[f"{a}__minus__{b}__gold_introduced_to_pool"] = js(
                [c for c in ra["ranked"] if c not in set(rb["ranked"]) and c in ra["relevant"]])
        rows.append(row)
    return rows


def candidate_rows(runs: dict, questions: list[dict]) -> list[dict]:
    """Every clause that graph expansion or amendment awareness returned, as the retriever reported it."""
    rows = []
    for q in questions:
        hybrid_pool = set(runs[(q["id"], "hybrid")]["ranked"])
        for cid in CONFIG_IDS[1:]:
            run = runs[(q["id"], cid)]
            for rank, r in enumerate(run["results"], start=1):
                if "graph" not in r.sources and "amendment" not in r.sources:
                    continue
                scores = r.component_scores
                rows.append({
                    "question_id": q["id"], "config": cid, "clause_id": r.clause.clause_id,
                    "clause_ref": r.clause.clause_ref, "document": r.clause.doc_id,
                    "is_amendment_clause": r.clause.is_amendment, "pool_rank": rank,
                    "in_top5": rank <= K_PRIMARY, "in_top8": rank <= K_WIDE,
                    "in_hybrid_pool": r.clause.clause_id in hybrid_pool,
                    "added_vs_hybrid": r.clause.clause_id not in hybrid_pool,
                    "is_gold": r.clause.clause_id in run["relevant"],
                    "sources": js(list(r.sources)), "final_score": r.score,
                    "rrf": scores.get("rrf"), "graph_score_normalised": scores.get("graph"),
                    "graph_score_raw": scores.get("graph_raw"), "notes_as_returned": js(list(r.notes)),
                })
    return rows


def introduced_gold_rows(runs: dict, questions: list[dict]) -> list[dict]:
    rows = []
    for a, b, kind, meaning in PAIRS:
        for q in questions:
            ra, rb = runs[(q["id"], a)], runs[(q["id"], b)]
            b_pool = set(rb["ranked"])
            for rank, r in enumerate(ra["results"], start=1):
                if r.clause.clause_id in ra["relevant"] and r.clause.clause_id not in b_pool:
                    rows.append({
                        "comparison": f"{a} vs {b}", "kind": kind, "meaning": meaning, "question_id": q["id"],
                        "question_type": ra["question_type"], "gold_clause_id": r.clause.clause_id,
                        "clause_ref": r.clause.clause_ref, "rank_in_pool_of_A": rank,
                        "in_top5_of_A": rank <= K_PRIMARY, "in_top8_of_A": rank <= K_WIDE,
                        "sources": js(list(r.sources)), "graph_score_raw": r.component_scores.get("graph_raw"),
                    })
    return rows


def summary_by_config(runs: dict, questions: list[dict]) -> pd.DataFrame:
    rows = []
    for cid in CONFIG_IDS:
        selected = [runs[(q["id"], cid)] for q in questions]
        row = {"config": cid, "n_questions": len(selected)}
        for name in METRIC_NAMES:
            values = [r[name] for r in selected]
            row[name], row[f"{name}_ci_low"], row[f"{name}_ci_high"] = mean_ci(values)
        added = [[c for c in runs[(q["id"], cid)]["ranked"] if c not in set(runs[(q["id"], "hybrid")]["ranked"])]
                 for q in questions]
        gold_added = [[c for c in lst if c in runs[(q["id"], cid)]["relevant"]] for lst, q in zip(added, questions)]
        row.update({
            "mean_pool_size": float(np.mean([len(r["ranked"]) for r in selected])),
            "mean_added_vs_hybrid": float(np.mean([len(x) for x in added])),
            "questions_with_added_candidates": sum(1 for x in added if x),
            "questions_where_gold_is_added_vs_hybrid": sum(1 for x in gold_added if x),
            "gold_clauses_added_vs_hybrid": sum(len(x) for x in gold_added),
            "questions_top8_order_differs_from_hybrid": sum(
                1 for q in questions if runs[(q["id"], cid)]["ranked"][:K_WIDE] != runs[(q["id"], "hybrid")]["ranked"][:K_WIDE]),
            "questions_top8_set_differs_from_hybrid": sum(
                1 for q in questions if set(runs[(q["id"], cid)]["ranked"][:K_WIDE]) != set(runs[(q["id"], "hybrid")]["ranked"][:K_WIDE])),
        })
        rows.append(row)
    return pd.DataFrame(rows)


def summary_by_type(runs: dict, questions: list[dict]) -> pd.DataFrame:
    rows = []
    for qtype in sorted({q.get("question_type", "") for q in questions}):
        chosen = [q for q in questions if q.get("question_type", "") == qtype]
        for cid in CONFIG_IDS:
            row = {"question_type": qtype, "config": cid, "n_questions": len(chosen)}
            for name in METRIC_NAMES:
                row[name] = float(np.mean([runs[(q["id"], cid)][name] for q in chosen]))
            row["questions_where_gold_is_added_vs_hybrid"] = sum(
                1 for q in chosen if any(c not in set(runs[(q["id"], "hybrid")]["ranked"]) and c in runs[(q["id"], cid)]["relevant"]
                                         for c in runs[(q["id"], cid)]["ranked"]))
            rows.append(row)
    return pd.DataFrame(rows)


def comparison_table(runs: dict, questions: list[dict]) -> pd.DataFrame:
    rows = []
    for a, b, kind, meaning in PAIRS:
        ra = [runs[(q["id"], a)] for q in questions]
        rb = [runs[(q["id"], b)] for q in questions]
        row = {"kind": kind, "A": a, "B": b, "comparison": f"{a} minus {b}", "meaning": meaning, "n_questions": len(questions)}
        for name in METRIC_NAMES:
            row[f"{name}__mean_A"] = float(np.mean([r[name] for r in ra]))
            row[f"{name}__mean_B"] = float(np.mean([r[name] for r in rb]))
            row[f"{name}__mean_delta"], row[f"{name}__delta_ci_low"], row[f"{name}__delta_ci_high"] = paired_bootstrap(
                [r[name] for r in ra], [r[name] for r in rb])
        for name in ("recall_at_5", "recall_at_8"):
            diffs = [x[name] - y[name] for x, y in zip(ra, rb)]
            row[f"{name}__questions_A_better"] = sum(d > 1e-12 for d in diffs)
            row[f"{name}__questions_A_worse"] = sum(d < -1e-12 for d in diffs)
            row[f"{name}__questions_tied"] = sum(abs(d) <= 1e-12 for d in diffs)
        introduced = [[c for c in x["ranked"] if c not in set(y["ranked"]) and c in x["relevant"]] for x, y in zip(ra, rb)]
        row["questions_where_A_introduces_gold_to_pool"] = sum(1 for g in introduced if g)
        row["gold_clauses_introduced_to_pool"] = sum(len(g) for g in introduced)
        row["questions_where_A_adds_candidates_to_pool"] = sum(
            1 for x, y in zip(ra, rb) if set(x["ranked"]) - set(y["ranked"]))
        for k in (K_PRIMARY, K_WIDE):
            gained = [set(gold_in(x, k)) - set(gold_in(y, k)) for x, y in zip(ra, rb)]
            lost = [set(gold_in(y, k)) - set(gold_in(x, k)) for x, y in zip(ra, rb)]
            row[f"questions_gold_gained_in_top{k}"] = sum(1 for g in gained if g)
            row[f"questions_gold_lost_from_top{k}"] = sum(1 for g in lost if g)
        row["questions_top8_order_differs"] = sum(1 for x, y in zip(ra, rb) if x["ranked"][:K_WIDE] != y["ranked"][:K_WIDE])
        row["questions_top8_set_differs"] = sum(1 for x, y in zip(ra, rb) if set(x["ranked"][:K_WIDE]) != set(y["ranked"][:K_WIDE]))
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ integrity checks
def hybrid_pool_exclusions(runs: dict, questions: list[dict]) -> list[dict]:
    """Cases where a richer configuration's pool lacks a clause that the hybrid pool contains.

    Graph expansion and amendment awareness are expected only to ADD candidates, so the expected result is an empty
    list. The cases are only reported; no result is altered and the run is not stopped.
    """
    cases = []
    for q in questions:
        hybrid = runs[(q["id"], "hybrid")]
        for cid in CONFIG_IDS[1:]:
            other = set(runs[(q["id"], cid)]["ranked"])
            missing = [c for c in hybrid["ranked"] if c not in other]          # in the hybrid pool's own ranked order
            if missing:
                cases.append({"question_id": q["id"], "config": cid, "n_missing": len(missing),
                              "missing_clause_ids": missing,
                              "missing_gold_clause_ids": [c for c in missing if c in hybrid["relevant"]]})
    return cases


def build_integrity_warnings(checks: dict) -> list[dict]:
    """Warnings for facts that are expected to hold but do not. Reported only; nothing is aborted or altered."""
    warnings = []
    cases = checks["hybrid_pool_exclusions"]
    if cases:
        warnings.append({
            "check": "hybrid_pool_contained_in_every_other_pool",
            "message": (f"INTEGRITY WARNING: in {len(cases)} case(s) a richer configuration's candidate pool does NOT contain "
                        "every clause of the hybrid pool, although graph expansion and amendment awareness are expected only "
                        "to ADD candidates. The results were not altered; the affected cases are listed with this warning."),
            "n_cases": len(cases), "n_hybrid_clauses_missing_in_total": sum(c["n_missing"] for c in cases),
            "cases": cases})
    return warnings


def print_integrity_report(warnings: list[dict]) -> None:
    if not warnings:
        print("Integrity: every richer pool contains the whole hybrid pool (no warnings).")
        return
    for warning in warnings:
        print(f"\n{warning['message']}")
        for case in warning["cases"][:10]:
            gold = f" ({len(case['missing_gold_clause_ids'])} of them gold)" if case["missing_gold_clause_ids"] else ""
            print(f"    {case['question_id']} / {case['config']}: {case['n_missing']} hybrid-pool clause(s) missing{gold}: "
                  f"{case['missing_clause_ids'][:5]}{' ...' if case['n_missing'] > 5 else ''}")
        if len(warning["cases"]) > 10:
            print(f"    ... and {len(warning['cases']) - 10} more case(s); all are in run_info.json -> integrity_warnings.")
    print("")


def describe_vector_db(comparison: dict) -> str:
    """One console line (or warning) about the vector database fingerprint comparison."""
    verdict = comparison["verdict"]
    if verdict == "identical":
        return f"Vector database ({comparison['identical_files']} files, SHA-256 per file): identical before and after."
    if verdict == "no_vector_db_folder":
        return "Vector database: " + comparison["verdict_text"]
    detail = (f"modified={comparison['modified_files']}, added={comparison['added_files']}, "
              f"removed={comparison['removed_files']}, could not be hashed={[u['path'] for u in comparison['unverifiable_files']]}")
    label = "CHANGED" if verdict == "changed" else "NOT FULLY VERIFIED"
    return (f"[WARNING] Vector database {label}: {comparison['verdict_text']}\n    {detail}\n"
            "    Details: run_info.json -> vector_db_comparison. The retrieval results were not altered.")


def integrity_checks(runs: dict, questions: list[dict]) -> dict:
    """Facts about the retrieval output itself, recorded in run_info.json (never used to alter any result)."""
    exclusions = hybrid_pool_exclusions(runs, questions)
    checks = {
        "no_duplicate_ids_in_any_pool": all(len(v["ranked"]) == len(set(v["ranked"])) for v in runs.values()),
        "hybrid_pool_contained_in_every_other_pool": not exclusions,
        "hybrid_pool_exclusions": exclusions,
        "no_rerank_timing_or_component_score_anywhere": not any(
            "rerank" in v["timings"] or any("rerank" in r.component_scores for r in v["results"]) for v in runs.values()),
        "hybrid_has_no_graph_or_amendment_source": not any(
            {"graph", "amendment"} & set(r.sources) for q in questions for r in runs[(q["id"], "hybrid")]["results"]),
        "hybrid_amendment_has_no_graph_source": not any(
            "graph" in r.sources for q in questions for r in runs[(q["id"], "hybrid_amendment")]["results"]),
        "hybrid_graph_has_no_amendment_source": not any(
            "amendment" in r.sources for q in questions for r in runs[(q["id"], "hybrid_graph")]["results"]),
        "hybrid_pool_sizes_min_max": [min(len(runs[(q["id"], "hybrid")]["ranked"]) for q in questions),
                                      max(len(runs[(q["id"], "hybrid")]["ranked"]) for q in questions)],
        "questions_with_warnings": sorted({v["question_id"] for v in runs.values() if v["warnings"]}),
    }
    return checks


# ------------------------------------------------------------------------------------------------ main
def main() -> int:
    started = time.perf_counter()
    before = input_fingerprint()          # taken first, so anything ChromaDB does while opening the index is also seen
    try:
        clauses = load_clauses()
        questions, load_report = load_evaluation_questions(settings.evaluation_questions_path, clauses)
        retriever = create_retriever(reranker=CrossEncoderMustNotRun())      # the real cross-encoder is never created
    except (FileNotFoundError, NoVerifiedQuestionsError, RuntimeError, EmbeddingModelError) as exc:
        print(f"[ERROR] {exc}")
        return 1
    if retriever.graph is None:
        print("[ERROR] Knowledge graph missing. Run scripts/build_knowledge_graph.py first.")
        return 1
    if [q["id"] for q in questions] != EXPECTED_QUESTION_IDS:
        print(f"[ERROR] Expected exactly the verified questions Q001-Q030 but found {len(questions)}: "
              f"{[q['id'] for q in questions]}. Nothing was run.")
        return 1
    for config_id, flags in CONFIGS:
        if MODE_PRESETS.get(config_id) != flags or flags.use_rerank:
            print(f"[ERROR] The existing preset '{config_id}' no longer has the flags this diagnostic expects "
                  f"({flags}). Nothing was run.")
            return 1

    clauses_by_id = {c.clause_id: c for c in clauses}
    runs: dict[tuple[str, str], dict] = {}
    calls = 0
    print(f"Running {len(CONFIGS)} configurations x {len(questions)} questions = {len(CONFIGS) * len(questions)} retrievals "
          "(no cross-encoder) ...")
    for q in questions:
        for config_id, flags in CONFIGS:
            t0 = time.perf_counter()
            output = retriever.retrieve(q["question"], mode=config_id, top_k=POOL_TOP_K, config=flags)
            runs[(q["id"], config_id)] = evaluate_run(q, config_id, output, time.perf_counter() - t0, clauses, clauses_by_id)
            calls += 1
    if CrossEncoderMustNotRun.calls:
        print("[ERROR] The cross-encoder tripwire was touched. Results discarded; nothing was written.")
        return 2

    checks = integrity_checks(runs, questions)
    checks["cross_encoder_calls"] = CrossEncoderMustNotRun.calls
    checks["retrieval_calls"] = calls
    integrity_warnings = build_integrity_warnings(checks)
    ranked_lists, comparison = ranked_list_rows(runs, questions), comparison_rows(runs, questions)
    candidates, introduced = candidate_rows(runs, questions), introduced_gold_rows(runs, questions)
    by_config, by_type, versus = summary_by_config(runs, questions), summary_by_type(runs, questions), comparison_table(runs, questions)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = make_output_folder(settings.evaluation_results_dir, stamp)
    tables = {
        "per_question_ranked_lists.csv": pd.DataFrame(ranked_lists),
        "per_question_comparison.csv": pd.DataFrame(comparison),
        "graph_amendment_candidates.csv": pd.DataFrame(candidates, columns=[
            "question_id", "config", "clause_id", "clause_ref", "document", "is_amendment_clause", "pool_rank", "in_top5",
            "in_top8", "in_hybrid_pool", "added_vs_hybrid", "is_gold", "sources", "final_score", "rrf",
            "graph_score_normalised", "graph_score_raw", "notes_as_returned"]),
        "graph_introduced_gold.csv": pd.DataFrame(introduced, columns=[
            "comparison", "kind", "meaning", "question_id", "question_type", "gold_clause_id", "clause_ref",
            "rank_in_pool_of_A", "in_top5_of_A", "in_top8_of_A", "sources", "graph_score_raw"]),
        "summary_by_config.csv": by_config, "summary_by_question_type.csv": by_type, "comparison_vs_baselines.csv": versus,
    }
    for name, table in tables.items():
        table.to_csv(folder / name, index=False, encoding="utf-8-sig")        # BOM so Excel on Windows reads it right

    after = input_fingerprint()
    vector_db_comparison = compare_vector_db(before["vector_db"], after["vector_db"])
    run_info = {
        "diagnostic": "graph expansion and amendment awareness, candidate stage, BEFORE cross-encoder reranking",
        "script": "scripts/diagnose_graph_prerank_contribution.py", "output_folder": str(folder),
        "created": datetime.now().isoformat(timespec="seconds"), "runtime_seconds": round(time.perf_counter() - started, 2),
        "questions": [q["id"] for q in questions], "question_load_report": {
            "total_entries": load_report.total_entries, "usable": load_report.usable},
        "configurations": {cid: {"use_vector": f.use_vector, "use_bm25": f.use_bm25, "use_graph": f.use_graph,
                                 "use_amendment": f.use_amendment, "use_rerank": f.use_rerank} for cid, f in CONFIGS},
        "existing_presets_with_identical_flags": CONFIG_IDS, "pool_top_k_requested": POOL_TOP_K,
        "k_primary": K_PRIMARY, "k_wide": K_WIDE,
        "settings_used": {"candidate_k": settings.candidate_k, "rrf_k": settings.rrf_k, "context_top_k": settings.context_top_k,
                          "metric_k": settings.metric_k, "graph_seed_k": settings.graph_seed_k,
                          "graph_max_hops": settings.graph_max_hops, "graph_max_added": settings.graph_max_added,
                          "graph_hub_fraction": settings.graph_hub_fraction,
                          "embedding_model": settings.embedding_model_name},
        "checks": checks,
        "inputs_before": before, "inputs_after": after,
        "input_files_unchanged": {k: before[k] == after[k] for k in
                                  ("clauses_json", "knowledge_graph_json", "evaluation_questions_json")},
        "vector_db_comparison": vector_db_comparison,
        "integrity_warnings": integrity_warnings,
        "environment": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__},
        "notes": [
            "Recall@k, MRR and nDCG use the project's own functions in src/evaluation/metrics.py, unchanged.",
            "One retrieval per question per configuration. The top-8 list is the first 8 entries of the ranked pool; "
            "by code inspection top_k only truncates the final list (hybrid_search.py), so no separate top_k=8 call was made "
            "and none was compared.",
            "Provenance (sources), scores (rrf, graph, graph_raw) and notes are copied from the retrieval output; empty "
            "cells mean the retriever did not report that value for that clause. Notes mix graph reasons and amendment "
            "notes exactly as returned and are not interpreted.",
            "Older experiment results (for example graph rows of an earlier summary.csv) were produced before the graph "
            "scores were normalised; this diagnostic uses the current code.",
            "The vector database folder is fingerprinted with SHA-256 per file before the retriever is created and again "
            "after the results are written; any difference is reported in vector_db_comparison, and file sizes alone are "
            "never used to claim it is unchanged. This script writes no index, but ChromaDB may modify its own files when "
            "it is opened or read.",
        ],
    }
    (folder / "run_info.json").write_text(json.dumps(run_info, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---- console summary -----------------------------------------------------------------------------------------
    show = ["config", "recall_at_5", "recall_at_8", "pool_recall", "mrr_at_8", "ndcg_at_5", "mean_pool_size",
            "mean_added_vs_hybrid", "questions_where_gold_is_added_vs_hybrid"]
    with pd.option_context("display.width", 240, "display.max_columns", None):
        print("\nCANDIDATE-STAGE RESULTS (30 questions, no reranking):")
        print(by_config[show].round(3).to_string(index=False))
        print("\nPRIMARY COMPARISONS (A minus B, paired over questions):")
        view = versus[versus["kind"] == "primary"][[
            "comparison", "recall_at_5__mean_delta", "recall_at_5__delta_ci_low", "recall_at_5__delta_ci_high",
            "recall_at_8__mean_delta", "recall_at_8__delta_ci_low", "recall_at_8__delta_ci_high",
            "questions_where_A_introduces_gold_to_pool", "gold_clauses_introduced_to_pool"]]
        print(view.round(3).to_string(index=False))
    graph_vs_hybrid = versus[(versus["A"] == "hybrid_graph") & (versus["B"] == "hybrid")].iloc[0]
    introduced_clauses = int(graph_vs_hybrid["gold_clauses_introduced_to_pool"])
    print(f"\nGraph expansion alone introduced gold evidence that is NOT in the hybrid pool on "
          f"{int(graph_vs_hybrid['questions_where_A_introduces_gold_to_pool'])} of {len(questions)} questions "
          f"({introduced_clauses} gold clause{'' if introduced_clauses == 1 else 's'}).")
    print(f"Input files (clauses, graph, evaluation questions) unchanged: {all(run_info['input_files_unchanged'].values())}; "
          f"cross-encoder calls: {CrossEncoderMustNotRun.calls}; retrievals: {calls}; runtime {run_info['runtime_seconds']} s.")
    print(describe_vector_db(vector_db_comparison))
    print_integrity_report(integrity_warnings)
    print(f"Saved to {folder}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
