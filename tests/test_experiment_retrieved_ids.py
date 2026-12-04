"""The experiment runner saves the ranked retrieved clause ids for every question of every experiment.

A fake retriever returns known rankings, so the expected ids (and the expected metric values, worked out by hand)
do not depend on the code under test.
"""
import json
import math
from types import SimpleNamespace

import pandas as pd
import pytest

from src.evaluation import metrics
from src.evaluation.experiment_runner import (
    EXPERIMENTS, QuestionLoadReport, run_all_experiments, run_experiment, save_results,
)
from src.schemas import Clause

BASE_COLUMNS = ["question_id", "question_type", "recall_at_5", "mrr", "ndcg_at_5", "retrieval_latency_s"]
IDS_COLUMN = "retrieved_clause_ids"
GENERATION_COLUMNS = ["total_latency_s", "insufficient_evidence", "generation_error", "answer_correctness",
                      "evidence_coverage", "citation_precision", "unsupported_claim_rate"]


def make_clause(number):
    return Clause(clause_id=f"d::rule_{number}", doc_id="d", document_name="Doc", document_date=None,
                  document_year=2022, is_amendment=False, clause_ref=f"Rule {number}", text=f"text of rule {number}",
                  page_start=1, page_end=1, rule_number=str(number))


CLAUSES = [make_clause(n) for n in range(1, 7)]


def gold(*numbers):
    return [{"doc_id": "d", "clause_ref": f"Rule {n}"} for n in numbers]


def question(qid, qtype, text, *numbers):
    return {"id": qid, "question_type": qtype, "question": text, "gold_evidence": gold(*numbers),
            "key_points": ["rule applies"], "verified": True}


QUESTIONS = [
    question("Q1", "single_hop", "first question", 5),
    question("Q2", "multi_hop", "second question", 3, 6),
    question("Q3", "amendment", "third question (nothing is retrieved)", 1),
    question("Q4", "single_hop", "fourth question (awkward ids)", 5),
]
# The ranking the fake retriever returns, best first. Deliberately NOT sorted alphabetically or numerically.
RANKINGS = {
    "first question": ["d::rule_2", "d::rule_5", "d::rule_1"],
    "second question": ["d::rule_3", "d::rule_1", "d::rule_2", "d::rule_4", "d::rule_5", "d::rule_6"],
    "third question (nothing is retrieved)": [],
    "fourth question (awkward ids)": ["d::rule_é,1", 'd::"quoted" id', "d::ünï", "d::rule_5", "d::line\nbreak"],
}


class FakeRetriever:
    """Returns ``ids_for(mode, query)`` as the ranked results and remembers every call."""

    def __init__(self, ids_for):
        self.ids_for, self.calls = ids_for, []

    def retrieve(self, query, mode=None, top_k=None, **kwargs):
        self.calls.append((mode, query, top_k))
        results = [SimpleNamespace(clause=SimpleNamespace(clause_id=i)) for i in self.ids_for(mode, query)]
        return SimpleNamespace(results=results, mode=mode)


def fixed(mode, query):
    return RANKINGS[query]


def rotated(mode, query):
    """A different ranking for every experiment's mode, so a mix-up between experiments would be visible."""
    ids = ["d::rule_1", "d::rule_2", "d::rule_3", "d::rule_4", "d::rule_5", "d::rule_6"]
    shift = list(EXPERIMENTS.values()).index(mode) + len(query) % 3
    return ids[shift % len(ids):] + ids[:shift % len(ids)]


def assert_close(actual, expected):
    """Element-by-element comparison of two lists of floats (tolerance 1e-9)."""
    actual, expected = list(actual), list(expected)
    assert len(actual) == len(expected)
    assert all(math.isclose(a, e, rel_tol=1e-9, abs_tol=1e-12) for a, e in zip(actual, expected)), (actual, expected)


def decoded(frame):
    return [json.loads(cell) for cell in frame[IDS_COLUMN]]


def report():
    return QuestionLoadReport(total_entries=len(QUESTIONS), usable=len(QUESTIONS))


# ------------------------------------------------------------------------------------------ the ids are in the results
def test_every_row_contains_the_retrieved_clause_ids_in_ranked_order(test_settings):
    frame = run_experiment("hybrid", FakeRetriever(fixed), QUESTIONS, CLAUSES, config=test_settings)
    assert IDS_COLUMN in frame.columns and len(frame) == len(QUESTIONS)
    expected = [RANKINGS[q["question"]] for q in QUESTIONS]
    assert decoded(frame) == expected                                          # same ids, same order, nothing added
    assert any(ids != sorted(ids) for ids in expected)                         # the order tested is not just sorted order
    assert list(frame["question_id"]) == ["Q1", "Q2", "Q3", "Q4"]              # row i holds the ids of question i


def test_the_cell_is_exactly_the_json_dump_with_non_ascii_characters_kept(test_settings):
    frame = run_experiment("hybrid", FakeRetriever(fixed), QUESTIONS, CLAUSES, config=test_settings)
    assert list(frame[IDS_COLUMN]) == [json.dumps(RANKINGS[q["question"]], ensure_ascii=False) for q in QUESTIONS]
    awkward = frame[IDS_COLUMN].iloc[3]
    assert "é" in awkward and "\\u00e9" not in awkward and "ünï" in awkward   # ensure_ascii=False


def test_the_logged_ids_are_the_list_the_retriever_returned_for_the_requested_mode_and_depth(test_settings):
    retriever = FakeRetriever(fixed)
    run_experiment("hybrid_rerank", retriever, QUESTIONS, CLAUSES, config=test_settings)
    assert [(mode, query) for mode, query, _ in retriever.calls] == [("hybrid_rerank", q["question"]) for q in QUESTIONS]
    assert {top_k for _, _, top_k in retriever.calls} == {max(test_settings.context_top_k, test_settings.metric_k)}


def test_an_empty_retrieval_is_saved_as_an_empty_list_and_scores_zero(test_settings):
    row = run_experiment("hybrid", FakeRetriever(fixed), QUESTIONS, CLAUSES, config=test_settings).iloc[2]
    assert row[IDS_COLUMN] == "[]" and json.loads(row[IDS_COLUMN]) == []
    assert (row["recall_at_5"], row["mrr"], row["ndcg_at_5"]) == (0.0, 0.0, 0.0)


# ------------------------------------------------------------------------------------------ nothing existing changed
def test_the_existing_columns_keep_their_names_order_and_the_new_one_comes_last(test_settings):
    frame = run_experiment("hybrid", FakeRetriever(fixed), QUESTIONS, CLAUSES, config=test_settings)
    assert list(frame.columns) == BASE_COLUMNS + [IDS_COLUMN]


def test_the_metric_values_are_unchanged(test_settings):
    frame = run_experiment("hybrid", FakeRetriever(fixed), QUESTIONS, CLAUSES, config=test_settings).set_index("question_id")
    # Q1: gold Rule 5 is ranked 2nd.   Recall@5 = 1, MRR = 1/2, nDCG@5 = (1/log2(3)) / (1/log2(2)).
    assert_close(frame.loc["Q1", ["recall_at_5", "mrr", "ndcg_at_5"]], [1.0, 0.5, 1 / math.log2(3)])
    # Q2: gold Rules 3 and 6; Rule 3 is 1st, Rule 6 is 6th (outside the top 5).  Recall@5 = 1/2, MRR = 1,
    #     nDCG@5 = 1 / (1 + 1/log2(3)).
    assert_close(frame.loc["Q2", ["recall_at_5", "mrr", "ndcg_at_5"]], [0.5, 1.0, 1 / (1 + 1 / math.log2(3))])
    assert frame.loc["Q3", ["recall_at_5", "mrr", "ndcg_at_5"]].tolist() == [0.0, 0.0, 0.0]
    # Q4: gold Rule 5 is ranked 4th (deliberately below the top 3, so cutting a list short would show).
    #     Recall@5 = 1, MRR = 1/4, nDCG@5 = 1/log2(5).
    assert_close(frame.loc["Q4", ["recall_at_5", "mrr", "ndcg_at_5"]], [1.0, 1 / 4, 1 / math.log2(5)])
    assert frame["retrieval_latency_s"].ge(0).all()


def test_the_metrics_come_from_the_same_list_that_is_logged(test_settings):
    frame = run_experiment("hybrid", FakeRetriever(fixed), QUESTIONS, CLAUSES, config=test_settings)
    by_id = {c.clause_id: c for c in CLAUSES}
    for q, (_, row) in zip(QUESTIONS, frame.iterrows()):
        logged, relevant = json.loads(row[IDS_COLUMN]), metrics.relevant_clause_ids(CLAUSES, q["gold_evidence"])
        assert row["recall_at_5"] == metrics.recall_at_k(logged, by_id, q["gold_evidence"], 5)
        assert row["mrr"] == metrics.reciprocal_rank(logged, relevant)
        assert row["ndcg_at_5"] == metrics.ndcg_at_k(logged, relevant, 5)


def test_the_summary_is_not_affected_by_the_new_column(test_settings):
    frames = run_all_experiments(FakeRetriever(rotated), QUESTIONS, CLAUSES, config=test_settings)
    with_ids = metrics.summarize(frames)
    without_ids = metrics.summarize({name: frame.drop(columns=[IDS_COLUMN]) for name, frame in frames.items()})
    pd.testing.assert_frame_equal(with_ids, without_ids)
    assert IDS_COLUMN not in with_ids.columns and not any(IDS_COLUMN in c for c in with_ids.columns)


# ------------------------------------------------------------------------------------------ every experiment
def test_every_experiment_logs_its_own_ranking_and_the_experiment_names_are_unchanged(test_settings):
    assert list(EXPERIMENTS) == ["exp1_vector_only", "exp2_bm25_only", "exp3_hybrid", "exp4_hybrid_amendment",
                                 "exp5_hybrid_graph", "exp6_hybrid_graph_amendment", "exp7_full_graphfuse",
                                 "exp8_hybrid_rerank"]
    assert EXPERIMENTS["exp7_full_graphfuse"] == "hybrid_graph_amendment_rerank"
    retriever = FakeRetriever(rotated)
    frames = run_all_experiments(retriever, QUESTIONS, CLAUSES, config=test_settings)
    assert list(frames) == list(EXPERIMENTS)
    for name, mode in EXPERIMENTS.items():
        assert list(frames[name].columns) == BASE_COLUMNS + [IDS_COLUMN], name
        assert decoded(frames[name]) == [rotated(mode, q["question"]) for q in QUESTIONS], name
    assert len({tuple(map(tuple, decoded(f))) for f in frames.values()}) > 1     # the experiments really differ here
    assert len(retriever.calls) == len(EXPERIMENTS) * len(QUESTIONS)


def test_a_custom_experiment_list_logs_ids_too(test_settings):
    frames = run_all_experiments(FakeRetriever(rotated), QUESTIONS, CLAUSES, experiments={"only_one": "hybrid_rerank"},
                                 config=test_settings)
    assert list(frames) == ["only_one"] and decoded(frames["only_one"])[0] == rotated("hybrid_rerank", "first question")


# ------------------------------------------------------------------------------------------ answer generation
class FakeGenerator:
    def __init__(self, error=None):
        self.error = error

    def generate(self, question_text, results):
        return SimpleNamespace(answer="Rule five applies to the producer [E1].", latency_seconds=0.25,
                               insufficient_evidence=False, error=self.error, evidence_map={"E1": "d::rule_5"},
                               cited_clause_ids=["d::rule_5"])


@pytest.mark.parametrize("error", [None, "boom"])
def test_with_answer_generation_the_ids_are_still_logged_and_stay_the_last_column(test_settings, error):
    frame = run_experiment("hybrid", FakeRetriever(fixed), QUESTIONS, CLAUSES, generator=FakeGenerator(error),
                           config=test_settings)
    assert list(frame.columns) == BASE_COLUMNS + GENERATION_COLUMNS + [IDS_COLUMN]
    assert decoded(frame) == [RANKINGS[q["question"]] for q in QUESTIONS]
    assert frame["generation_error"].tolist() == [error or ""] * len(QUESTIONS)
    if error:                                           # no answer -> the answer metrics stay NaN, never zero
        assert frame["answer_correctness"].isna().all()
    else:
        assert frame["answer_correctness"].notna().all() and frame["citation_precision"].notna().all()


# ------------------------------------------------------------------------------------------ saving
def test_save_results_writes_the_ids_into_every_per_question_csv(test_settings):
    frames = run_all_experiments(FakeRetriever(rotated), QUESTIONS, CLAUSES, config=test_settings)
    folder = save_results(frames, report(), with_generation=False, config=test_settings)
    for name, mode in EXPERIMENTS.items():
        saved = pd.read_csv(folder / f"per_question_{name}.csv")
        assert list(saved.columns) == BASE_COLUMNS + [IDS_COLUMN], name
        assert [json.loads(cell) for cell in saved[IDS_COLUMN]] == [rotated(mode, q["question"]) for q in QUESTIONS], name
        assert saved["question_id"].tolist() == [q["id"] for q in QUESTIONS]
        for metric in ("recall_at_5", "mrr", "ndcg_at_5"):
            assert_close(saved[metric], frames[name][metric])
    assert (folder / "summary.csv").is_file() and (folder / "run_info.json").is_file()


def test_ids_with_commas_quotes_newlines_and_accents_survive_the_csv_round_trip(test_settings):
    frames = {"exp_awkward": run_experiment("hybrid", FakeRetriever(fixed), QUESTIONS, CLAUSES, config=test_settings)}
    folder = save_results(frames, report(), with_generation=False, config=test_settings)
    path = folder / "per_question_exp_awkward.csv"
    saved = pd.read_csv(path, encoding="utf-8")
    assert [json.loads(cell) for cell in saved[IDS_COLUMN]] == [RANKINGS[q["question"]] for q in QUESTIONS]
    assert saved[IDS_COLUMN].iloc[2] == "[]"                                    # an empty list is not read back as missing
    raw = path.read_text(encoding="utf-8")
    assert "é" in raw and "\\u00e9" not in raw                                  # readable, not escaped
    assert saved[IDS_COLUMN].iloc[3] == frames["exp_awkward"][IDS_COLUMN].iloc[3]


def test_the_summary_csv_holds_only_the_metrics(test_settings):
    frames = run_all_experiments(FakeRetriever(rotated), QUESTIONS, CLAUSES, config=test_settings)
    folder = save_results(frames, report(), with_generation=False, config=test_settings)
    summary = pd.read_csv(folder / "summary.csv")
    assert list(summary["experiment"]) == list(EXPERIMENTS) and IDS_COLUMN not in summary.columns
    for name in EXPERIMENTS:
        assert_close([summary.set_index("experiment").loc[name, "mrr"]], [frames[name]["mrr"].mean()])


def test_saving_never_touches_an_older_results_folder(test_settings):
    old = test_settings.evaluation_results_dir / "run_20200101_000000"
    old.mkdir(parents=True)
    (old / "per_question_exp1_vector_only.csv").write_text("question_id,mrr\nQ1,0.5\n", encoding="utf-8")
    (old / "summary.csv").write_text("experiment,mrr\nexp1_vector_only,0.5\n", encoding="utf-8")
    before = {p.name: p.read_bytes() for p in old.iterdir()}
    frames = run_all_experiments(FakeRetriever(rotated), QUESTIONS, CLAUSES, config=test_settings)
    folder = save_results(frames, report(), with_generation=False, config=test_settings)
    assert folder != old and folder.parent == old.parent
    assert {p.name: p.read_bytes() for p in old.iterdir()} == before            # the old files are byte-for-byte the same
    assert IDS_COLUMN not in (old / "per_question_exp1_vector_only.csv").read_text(encoding="utf-8")
