"""Tests for evaluation metrics and the experiment runner's safeguards."""
import json
import math

import pytest

from src.evaluation import metrics
from src.evaluation.experiment_runner import (
    NoVerifiedQuestionsError, load_evaluation_questions, run_experiment,
)
from src.retrieval.bm25_search import BM25Index
from src.retrieval.hybrid_search import HybridRetriever
from tests.conftest import ORIGINAL_DOC_ID


def cid(clauses, ref):
    return [c.clause_id for c in clauses if c.doc_id == ORIGINAL_DOC_ID and c.clause_ref == ref][0]


GOLD = [{"doc_id": ORIGINAL_DOC_ID, "clause_ref": "Rule 3"}]


def test_gold_matching_is_hierarchical_and_boundary_safe(clauses):
    by_ref = {c.clause_ref: c for c in clauses if c.doc_id == ORIGINAL_DOC_ID}
    assert metrics.clause_matches_gold(by_ref["Rule 3(1)"], {"clause_ref": "Rule 3"})
    assert metrics.clause_matches_gold(by_ref["Rule 3(1)"], {"clause_ref": "Rule 3(1)"})
    assert not metrics.clause_matches_gold(by_ref["Rule 3(1)"], {"clause_ref": "Rule 3(2)"})
    assert not metrics.clause_matches_gold(by_ref["Rule 3(1)"], {"clause_ref": "Rule 30"})
    assert not metrics.clause_matches_gold(by_ref["Rule 3(1)"], {"doc_id": "other", "clause_ref": "Rule 3"})
    assert metrics.clause_matches_gold(by_ref["Schedule I"], {"clause_ref": "Schedule I"})


def test_recall_mrr_ndcg_values(clauses):
    by_id = {c.clause_id: c for c in clauses}
    relevant = metrics.relevant_clause_ids(clauses, GOLD)
    assert len(relevant) == 2                               # Rule 3(1) and 3(2)
    r31, r32, other = cid(clauses, "Rule 3(1)"), cid(clauses, "Rule 3(2)"), cid(clauses, "Rule 5")
    assert metrics.recall_at_k([other, r31], by_id, GOLD, 5) == 1.0
    assert metrics.recall_at_k([other, r31], by_id, GOLD, 1) == 0.0
    assert metrics.reciprocal_rank([other, r31], relevant) == 0.5
    assert metrics.reciprocal_rank([other], relevant) == 0.0
    assert metrics.ndcg_at_k([r31, r32], relevant, 5) == pytest.approx(1.0)
    expected = (1 / math.log2(3)) / (1 + 1 / math.log2(3))
    assert metrics.ndcg_at_k([other, r31], relevant, 5) == pytest.approx(expected)


def test_citation_precision_and_coverage(clauses):
    by_id = {c.clause_id: c for c in clauses}
    relevant = metrics.relevant_clause_ids(clauses, GOLD)
    r31, other = cid(clauses, "Rule 3(1)"), cid(clauses, "Rule 5")
    assert metrics.citation_precision([r31, other], relevant) == 0.5
    assert math.isnan(metrics.citation_precision([], relevant))
    assert metrics.evidence_coverage([r31], by_id, GOLD) == 1.0
    assert metrics.evidence_coverage([other], by_id, GOLD) == 0.0


def test_unsupported_claim_rate_proxy():
    evidence = {"E1": "Every producer shall register with the CPCB and obtain an EPR Certificate."}
    good = "A producer must register with the CPCB and obtain an EPR Certificate [E1]."
    uncited = "A producer must register with the CPCB and obtain an EPR Certificate."
    wrong = "Recyclers must pay a penalty of fifty thousand rupees every month [E1]."
    assert metrics.unsupported_claim_rate(good, evidence) == 0.0
    assert metrics.unsupported_claim_rate(uncited, evidence) == 1.0
    assert metrics.unsupported_claim_rate(wrong, evidence) == 1.0
    assert math.isnan(metrics.unsupported_claim_rate("INSUFFICIENT_EVIDENCE: nothing", evidence))


def test_answer_correctness_proxy():
    points = ["producer must register with the CPCB", "producer must file an annual return"]
    answer = "The producer must register with the CPCB before sale."
    assert metrics.answer_correctness(answer, points) == 0.5
    assert math.isnan(metrics.answer_correctness(answer, []))


def test_llm_judge_parsing_and_failure_handling():
    ok = metrics.judge_with_llm([], lambda m: 'x {"key_points_covered":[true,false],'
                                '"claims_total":4,"claims_unsupported":1} y', 2)
    assert ok == {"answer_correctness": 0.5, "unsupported_claim_rate": 0.25}
    bad = metrics.judge_with_llm([], lambda m: "not json", 2)
    assert math.isnan(bad["answer_correctness"])
    wrong_len = metrics.judge_with_llm([], lambda m: '{"key_points_covered":[true],"claims_total":1,'
                                       '"claims_unsupported":0}', 2)
    assert math.isnan(wrong_len["answer_correctness"])


def test_bootstrap_ci_and_summary():
    low, high = metrics.bootstrap_ci([0.0, 1.0, 1.0, 0.5, 0.75])
    assert 0 <= low <= high <= 1
    assert all(math.isnan(v) for v in metrics.bootstrap_ci([1.0]))
    import pandas as pd
    frame = pd.DataFrame({"recall_at_5": [1.0, 0.0], "mrr": [1.0, 0.5]})
    summary = metrics.summarize({"exp": frame})
    assert summary.loc[0, "recall_at_5"] == 0.5 and summary.loc[0, "n_questions"] == 2


# ---- runner safeguards ----------------------------------------------------------
def write_questions(path, entries):
    path.write_text(json.dumps({"questions": entries}), encoding="utf-8")
    return path



def test_template_dataset_is_rejected(clauses, test_settings, tmp_path):
    entries = [
        {
            "id": f"Q{i:03d}",
            "question": f"Template question {i}",
            "verified": False,
        }
        for i in range(1, 61)
    ]

    template = write_questions(
        tmp_path / "template_questions.json",
        entries,
    )

    assert len(entries) == 60
    assert not any(q["verified"] for q in entries)

    with pytest.raises(NoVerifiedQuestionsError):
        load_evaluation_questions(template, clauses)


def test_incomplete_entries_are_skipped_with_reasons(clauses, tmp_path):
    good = {"id": "Q1", "question": "What does a producer do?", "verified": True,
            "gold_evidence": GOLD, "key_points": ["register with CPCB"]}
    entries = [
        good,
        {**good, "id": "Q2", "verified": False},
        {**good, "id": "Q3", "question": ""},
        {**good, "id": "Q4", "gold_evidence": []},
        {**good, "id": "Q5", "key_points": []},
        {**good, "id": "Q6", "gold_evidence": [{"clause_ref": "Rule 999"}]},
    ]
    usable, report = load_evaluation_questions(write_questions(tmp_path / "q.json", entries), clauses)
    assert [q["id"] for q in usable] == ["Q1"]
    assert dict(report.skipped).keys() == {"Q2", "Q3", "Q4", "Q5", "Q6"}
    assert "matches no ingested clause" in dict(report.skipped)["Q6"]


def test_run_experiment_produces_metrics(clauses, test_settings):
    retriever = HybridRetriever(clauses, None, BM25Index(clauses), config=test_settings)
    question = {"id": "Q1", "question_type": "single_hop", "question": "producer annual return CPCB",
                "gold_evidence": GOLD, "key_points": ["x"]}
    frame = run_experiment("bm25", retriever, [question], clauses, config=test_settings)
    assert frame.loc[0, "recall_at_5"] == 1.0 and frame.loc[0, "mrr"] > 0
    assert "answer_correctness" not in frame        # no generation requested -> no answer metrics
