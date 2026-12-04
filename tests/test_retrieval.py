"""Tests for BM25, ChromaDB vector search, RRF, amendment links, hybrid retrieval and reranking.

Real embedding / cross-encoder models are replaced by tiny deterministic fakes
(see conftest.py), so these tests check the *logic* of the pipeline, not the
quality of real models.
"""
import pytest

from src.knowledge_graph.graph_builder import build_knowledge_graph
from src.retrieval.bm25_search import BM25Index, tokenize
from src.evaluation.experiment_runner import EXPERIMENTS, run_all_experiments
from src.retrieval.hybrid_search import (
    DEFAULT_MODE, MODE_ALIASES, MODE_PRESETS, AmendmentResolver, HybridRetriever, RetrievalConfig,
    reciprocal_rank_fusion,
)
from src.retrieval.vector_search import VectorStore
from tests.conftest import AMENDMENT_DOC_ID, ORIGINAL_DOC_ID


def ids_for(clauses, doc_id, ref):
    return [c.clause_id for c in clauses if c.doc_id == doc_id and c.clause_ref == ref][0]


@pytest.fixture()
def retriever(clauses, test_settings, fake_embedder, fake_reranker):
    store = VectorStore(test_settings.vector_db_dir, fake_embedder)
    store.index_clauses(clauses)
    return HybridRetriever(
        clauses=clauses, vector_store=store, bm25_index=BM25Index(clauses),
        graph=build_knowledge_graph(clauses), reranker=fake_reranker, config=test_settings,
    )


# ---- BM25 -------------------------------------------------------------------
def test_tokenize_drops_stopwords_and_plurals():
    assert tokenize("The producers shall file returns") == ["producer", "file", "return"]


def test_bm25_finds_exact_keyword_match(clauses):
    hits = BM25Index(clauses).search("environmental compensation", top_k=3)
    assert hits and hits[0].clause_id == ids_for(clauses, ORIGINAL_DOC_ID, "Rule 5")


def test_bm25_handles_empty_inputs(clauses):
    assert BM25Index(clauses).search("the of and", 5) == []   # only stop-words
    assert BM25Index([]).search("anything", 5) == []


# ---- Vector store --------------------------------------------------------------
def test_vector_store_indexes_and_searches(clauses, test_settings, fake_embedder):
    store = VectorStore(test_settings.vector_db_dir, fake_embedder)
    assert store.count() == 0
    assert store.index_clauses(clauses) == len(clauses)
    assert store.count() == len(clauses)
    hits = store.search("annual return CPCB", top_k=3)
    assert len(hits) == 3
    assert hits[0].score >= hits[1].score >= hits[2].score
    assert ids_for(clauses, ORIGINAL_DOC_ID, "Rule 3(2)") in [h.clause_id for h in hits]


def test_reindexing_replaces_old_data(clauses, test_settings, fake_embedder):
    store = VectorStore(test_settings.vector_db_dir, fake_embedder)
    store.index_clauses(clauses)
    store.index_clauses(clauses[:3])
    assert store.count() == 3


# ---- RRF ------------------------------------------------------------------------
def test_rrf_rewards_agreement_between_rankers():
    fused = reciprocal_rank_fusion({"vector": ["a", "b", "c"], "bm25": ["b", "a", "d"]}, k=60)
    assert fused["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["c"] == pytest.approx(1 / 63) and fused["d"] == pytest.approx(1 / 63)
    assert fused["a"] > fused["c"]


def test_rrf_single_list_keeps_order():
    fused = reciprocal_rank_fusion({"only": ["x", "y", "z"]})
    assert sorted(fused, key=fused.get, reverse=True) == ["x", "y", "z"]


# ---- Amendment resolver ----------------------------------------------------------
def test_amendment_links_original_and_amendment(clauses):
    resolver = AmendmentResolver(clauses)
    original = ids_for(clauses, ORIGINAL_DOC_ID, "Rule 3(2)")
    item2 = ids_for(clauses, AMENDMENT_DOC_ID, "Amendment item 2")
    assert item2 in resolver.related(original)
    assert original in resolver.related(item2)
    notes = resolver.amendment_notes(original)
    assert any("Amendment item 2" in n for n in notes)


def test_amendment_notes_respect_as_of_year(clauses):
    resolver = AmendmentResolver(clauses)
    original = ids_for(clauses, ORIGINAL_DOC_ID, "Rule 3(2)")
    assert resolver.amendment_notes(original, as_of_year=2099) == []   # amendment is from 2100


# ---- Hybrid retriever --------------------------------------------------------------
@pytest.mark.parametrize("mode", ["vector", "bm25", "hybrid", "hybrid_graph_rerank"])
def test_all_four_modes_return_ranked_results(retriever, mode):
    output = retriever.retrieve("producer annual return CPCB", mode=mode, top_k=5)
    assert output.results, mode
    assert [r.rank for r in output.results] == list(range(1, len(output.results) + 1))
    assert len(output.results) <= 5
    assert output.total_seconds >= 0


def test_hybrid_results_come_from_both_retrievers(retriever):
    output = retriever.retrieve("producer annual return CPCB", mode="hybrid", top_k=5)
    assert any({"vector", "bm25"} <= set(r.sources) for r in output.results)


def test_full_pipeline_adds_amendment_and_rerank_scores(retriever, clauses):
    output = retriever.retrieve("producer annual return CPCB", mode="hybrid_graph_rerank", top_k=8)
    refs = {r.clause.clause_ref: r for r in output.results}
    assert "Amendment item 2" in refs                       # linked to Rule 3(2)
    assert "rerank" in refs["Rule 3(2)"].component_scores
    assert any("amendment" in r.sources or "graph" in r.sources for r in output.results)
    scores = [r.score for r in output.results]
    assert scores == sorted(scores, reverse=True)
    assert any("Affected by amendment" in note for note in refs["Rule 3(2)"].notes)


def test_as_of_year_hides_newer_amendments(retriever):
    output = retriever.retrieve("annual return amendment", mode="hybrid_graph_rerank",
                                top_k=10, as_of_year=2099)
    assert all(not r.clause.is_amendment for r in output.results)
    assert all(not r.notes or all("Affected by" not in n for n in r.notes) for r in output.results)


def test_empty_query_returns_warning(retriever):
    output = retriever.retrieve("   ", mode="hybrid")
    assert output.results == [] and output.warnings


def test_unknown_mode_raises(retriever):
    with pytest.raises(ValueError, match="Unknown mode"):
        retriever.retrieve("anything", mode="magic")


def test_missing_components_raise_clear_errors(clauses, fake_embedder, test_settings):
    bare = HybridRetriever(clauses, vector_store=None, bm25_index=BM25Index(clauses), config=test_settings)
    with pytest.raises(ValueError, match="vector store"):
        bare.retrieve("producer", mode="vector")
    with pytest.raises(ValueError, match="knowledge graph"):
        bare.retrieve("producer", config=RetrievalConfig(use_vector=False, use_graph=True))
    with pytest.raises(ValueError, match="reranker"):
        bare.retrieve("producer", config=RetrievalConfig(use_vector=False, use_rerank=True))


def test_reranker_orders_by_score(fake_reranker, clauses):
    ranked = fake_reranker.rerank("environmental compensation penalty", clauses, top_k=2)
    assert ranked[0][0].clause_ref == "Rule 5"
    assert ranked[0][1] >= ranked[1][1]
    assert fake_reranker.rerank("q", []) == []


# ---- the seven experiment configurations ------------------------------------------------------
# (use_vector, use_bm25, use_graph, use_amendment, use_rerank)
# ---- the eight experiment configurations ------------------------------------------
# (use_vector, use_bm25, use_graph, use_amendment, use_rerank)
EIGHT_CONFIGURATIONS = {
    "vector":                        (True,  False, False, False, False),
    "bm25":                          (False, True,  False, False, False),
    "hybrid":                        (True,  True,  False, False, False),
    "hybrid_amendment":              (True,  True,  False, True,  False),
    "hybrid_graph":                  (True,  True,  True,  False, False),
    "hybrid_graph_amendment":        (True,  True,  True,  True,  False),
    "hybrid_graph_amendment_rerank": (True,  True,  True,  True,  True),
    "hybrid_rerank":                 (True,  True,  False, False, True),
}


def flags(config):
    return (
        config.use_vector,
        config.use_bm25,
        config.use_graph,
        config.use_amendment,
        config.use_rerank,
    )


def test_the_eight_presets_have_exactly_the_required_flags():
    assert list(MODE_PRESETS) == list(EIGHT_CONFIGURATIONS)
    for name, expected in EIGHT_CONFIGURATIONS.items():
        assert flags(MODE_PRESETS[name]) == expected, name
    assert len({flags(c) for c in MODE_PRESETS.values()}) == 8


def test_legacy_mode_name_is_an_alias_of_full_graphfuse(retriever):
    assert MODE_ALIASES == {"hybrid_graph_rerank": "hybrid_graph_amendment_rerank"}
    assert "hybrid_graph_rerank" not in MODE_PRESETS
    assert DEFAULT_MODE == "hybrid_graph_amendment_rerank"

    legacy = retriever.retrieve(
        "producer annual return CPCB", mode="hybrid_graph_rerank", top_k=8
    )
    full = retriever.retrieve(
        "producer annual return CPCB", mode="hybrid_graph_amendment_rerank", top_k=8
    )
    default = retriever.retrieve("producer annual return CPCB", top_k=8)

    ids = lambda out: [r.clause.clause_id for r in out.results]
    assert ids(legacy) == ids(full) == ids(default)
    assert legacy.mode == full.mode == DEFAULT_MODE


@pytest.mark.parametrize("mode", list(EIGHT_CONFIGURATIONS))
def test_each_flag_really_switches_its_component_in_retrieve(retriever, mode):
    use_vector, use_bm25, use_graph, use_amendment, use_rerank = (
        EIGHT_CONFIGURATIONS[mode]
    )

    out = retriever.retrieve("producer annual return CPCB", mode=mode, top_k=10)

    assert out.results and out.mode == mode

    sources = {source for r in out.results for source in r.sources}
    components = {key for r in out.results for key in r.component_scores}

    assert ("vector" in sources) == use_vector
    assert ("bm25" in sources) == use_bm25
    assert ("graph" in sources) == use_graph
    assert ("graph" in components) == use_graph
    assert ("amendment" in sources) == use_amendment
    assert any(
        "Affected by amendment" in n
        for r in out.results
        for n in r.notes
    ) == use_amendment
    assert ("rerank" in components) == use_rerank
    assert [r.rank for r in out.results] == list(range(1, len(out.results) + 1))


def test_hybrid_rerank_works_without_knowledge_graph(
    clauses, test_settings, fake_embedder, fake_reranker
):
    store = VectorStore(test_settings.vector_db_dir, fake_embedder)

    store.index_clauses(clauses)

    retriever_without_graph = HybridRetriever(
        clauses=clauses,
        vector_store=store,
        bm25_index=BM25Index(clauses),
        graph=None,
        reranker=fake_reranker,
        config=test_settings,
    )

    output = retriever_without_graph.retrieve(
        "producer annual return CPCB",
        mode="hybrid_rerank",
        top_k=8,
    )

    assert output.results
    assert output.mode == "hybrid_rerank"

    sources = {source for r in output.results for source in r.sources}
    components = {key for r in output.results for key in r.component_scores}

    assert "vector" in sources
    assert "bm25" in sources
    assert "rerank" in components
    assert "graph" not in sources
    assert "amendment" not in sources
    assert "graph" not in components


def test_experiment_runner_covers_all_eight_configurations_and_maps_each_to_its_mode(
    retriever, clauses, test_settings
):
    assert list(EXPERIMENTS.items()) == [
        ("exp1_vector_only", "vector"),
        ("exp2_bm25_only", "bm25"),
        ("exp3_hybrid", "hybrid"),
        ("exp4_hybrid_amendment", "hybrid_amendment"),
        ("exp5_hybrid_graph", "hybrid_graph"),
        ("exp6_hybrid_graph_amendment", "hybrid_graph_amendment"),
        ("exp7_full_graphfuse", "hybrid_graph_amendment_rerank"),
        ("exp8_hybrid_rerank", "hybrid_rerank"),
    ]

    assert set(EXPERIMENTS.values()) == set(MODE_PRESETS)

    question = {
        "id": "Q1",
        "question_type": "single_hop",
        "question": "producer annual return CPCB",
        "gold_evidence": [
            {"doc_id": ORIGINAL_DOC_ID, "clause_ref": "Rule 3(2)"}
        ],
        "key_points": ["x"],
    }

    frames = run_all_experiments(
        retriever, [question], clauses, config=test_settings
    )

    assert list(frames) == list(EXPERIMENTS)
    assert all(
        len(frame) == 1 and frame.loc[0, "recall_at_5"] >= 0
        for frame in frames.values()
    )