"""End-to-end smoke test of the Streamlit app using Streamlit's AppTest.

Real models and the real Groq API are replaced by fakes, and all files live in a
temporary folder, so the test is fast and never touches your data/ folder.
"""
import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.generation.answer_generator import AnswerGenerator
from src.knowledge_graph.graph_builder import load_graph
from src.pipeline import build_graph_artifacts, save_processed, build_vector_index
from src.retrieval.bm25_search import BM25Index
from src.retrieval.hybrid_search import HybridRetriever
from src.retrieval.vector_search import VectorStore
from tests.conftest import ORIGINAL_DOC_ID
from tests.test_generation import FakeGroq

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture()
def prepared_app(monkeypatch, ingestion_report, test_settings, fake_embedder, fake_reranker):
    save_processed(ingestion_report, test_settings)
    build_vector_index(ingestion_report.clauses, test_settings, fake_embedder)
    build_graph_artifacts(ingestion_report.clauses, test_settings)

    # One verified question so the evaluation tab has something to run (test data only).
    test_settings.evaluation_dir.mkdir(parents=True, exist_ok=True)
    (test_settings.evaluation_dir / "evaluation_questions.json").write_text(json.dumps({"questions": [{
        "id": "T1", "question": "What must a producer do about the annual return?",
        "question_type": "single_hop", "verified": True,
        "gold_evidence": [{"doc_id": ORIGINAL_DOC_ID, "clause_ref": "Rule 3(2)"}],
        "key_points": ["file annual return"]}]}), encoding="utf-8")

    def fake_create_retriever(*args, **kwargs):
        store = VectorStore(test_settings.vector_db_dir, fake_embedder)
        return HybridRetriever(ingestion_report.clauses, store, BM25Index(ingestion_report.clauses),
                               load_graph(test_settings.graph_path), fake_reranker, test_settings)

    reply = "The producer must file an annual return with the CPCB [E1]."
    for target in ("config.settings.settings", "src.pipeline.default_settings",
                   "src.evaluation.experiment_runner.default_settings"):
        monkeypatch.setattr(target, test_settings)
    monkeypatch.setattr("src.pipeline.create_retriever", fake_create_retriever)
    monkeypatch.setattr("src.generation.answer_generator.AnswerGenerator",
                        lambda: AnswerGenerator(client=FakeGroq(reply)))
    return AppTest.from_file(APP_PATH, default_timeout=90)


def test_ask_flow_shows_answer_evidence_and_graph(prepared_app):
    app = prepared_app.run()
    assert not app.exception
    app.sidebar.checkbox[0].set_value(True)              # generate answer
    app.text_area[0].set_value("What must a producer do about the annual return?")
    app.button[0].click().run()
    assert not app.exception, [e.value for e in app.exception]
    assert not app.error, [e.value for e in app.error]
    assert any("annual return" in m.value for m in app.markdown)
    assert any("Rule 3(2)" in e.label for e in app.expander)


def test_evaluation_tab_runs_retrieval_experiments(prepared_app):
    app = prepared_app.run()
    assert any("1 of 1 questions" in s.value for s in app.success)
    run_button = [b for b in app.button if b.label.startswith("Run retrieval")][0]
    run_button.click().run()
    assert not app.exception, [e.value for e in app.exception]
    assert not app.error, [e.value for e in app.error]
    app.run()   # reload: latest results folder is now displayed
    assert any("Latest results" in m.value for m in app.markdown)
