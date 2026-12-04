"""Rank fusion of the first-stage RRF ranking and the cross-encoder ranking (reranked modes only).

combined_score = 1 / (k + rrf_rank) + 1 / (k + rerank_rank)

Why: ordering by the cross-encoder alone threw away clauses that hybrid retrieval ranked very high but the
cross-encoder disliked (e.g. a correct clause at RRF rank 2 and cross-encoder rank 30).
"""
import dataclasses

import pytest

from src.knowledge_graph.graph_builder import build_knowledge_graph
from src.retrieval.bm25_search import BM25Index
from src.retrieval.hybrid_search import HybridRetriever, fuse_rrf_with_rerank
from src.retrieval.vector_search import VectorStore

QUERY = "producer annual return CPCB"


def order_of(fusion):
    """Clause ids sorted the way retrieve() sorts them: by combined score, ties keep pool order."""
    return sorted(fusion, key=lambda cid: fusion[cid][2], reverse=True)


# ----------------------------------------------------------------- the pure fusion function
def test_the_combined_score_follows_the_formula():
    fusion = fuse_rrf_with_rerank(["a", "b", "c"], ["a", "b", "c"], [0.1, 0.9, 0.5], k=60)
    # cross-encoder ranks: b=1, c=2, a=3
    assert fusion["a"] == (1, 3, pytest.approx(1 / 61 + 1 / 63))
    assert fusion["b"] == (2, 1, pytest.approx(1 / 62 + 1 / 61))
    assert fusion["c"] == (3, 2, pytest.approx(1 / 63 + 1 / 62))


def test_the_constant_k_is_used():
    low = fuse_rrf_with_rerank(["a", "b"], ["a", "b"], [0.0, 1.0], k=1)
    assert low["a"][2] == pytest.approx(1 / 2 + 1 / 3)
    assert low["b"][2] == pytest.approx(1 / 3 + 1 / 2)


def test_a_strong_rrf_rank_with_a_weak_cross_encoder_rank_is_not_thrown_away():
    # a: best RRF rank, worst cross-encoder score (like the Q001 clause). Cross-encoder alone would put it last.
    pool = ["a", "b", "c", "d"]
    fusion = fuse_rrf_with_rerank(pool, pool, [-2.764, 3.0, 2.0, 1.0], k=60)
    assert fusion["a"][0] == 1 and fusion["a"][1] == 4
    assert order_of(fusion) == ["b", "a", "c", "d"]               # a is second, not last


def test_a_clause_at_rrf_rank_2_and_cross_encoder_rank_30_moves_far_up():
    pool = [f"p{i}" for i in range(31)]
    target = "p1"                                                 # RRF rank 2
    scores = [100.0 - i for i in range(31)]                       # the cross-encoder agrees with RRF ...
    scores[1] = 70.5                                              # ... except for the target: between p29 and p30
    fusion = fuse_rrf_with_rerank(pool, pool, scores, k=60)
    assert fusion[target][0] == 2 and fusion[target][1] == 30
    assert order_of(fusion).index(target) + 1 <= 15               # pure cross-encoder order would be 30th


def test_a_candidate_without_an_rrf_score_stays_eligible_through_its_cross_encoder_rank():
    fusion = fuse_rrf_with_rerank(["a", "b", "x"], ["a", "b"], [0.5, 0.4, 0.9], k=60)
    rrf_rank, rerank_rank, combined = fusion["x"]
    assert rrf_rank is None and rerank_rank == 1
    assert combined == pytest.approx(1 / 61)                      # only the cross-encoder part
    assert order_of(fusion) == ["a", "b", "x"]                    # ranked, not dropped and not an error


def test_all_candidates_without_rrf_scores_are_ordered_by_the_cross_encoder():
    fusion = fuse_rrf_with_rerank(["x", "y", "z"], [], [0.1, 0.3, 0.2], k=60)
    assert order_of(fusion) == ["y", "z", "x"]


def test_equal_cross_encoder_scores_are_ranked_by_pool_position():
    fusion = fuse_rrf_with_rerank(["a", "b", "c"], ["a", "b", "c"], [1.0, 1.0, 1.0], k=60)
    assert [fusion[cid][1] for cid in ("a", "b", "c")] == [1, 2, 3]
    assert order_of(fusion) == ["a", "b", "c"]


def test_equal_combined_scores_keep_pool_order():
    # a: RRF 1 / cross-encoder 2, b: RRF 2 / cross-encoder 1  ->  exactly the same combined score
    fusion = fuse_rrf_with_rerank(["a", "b"], ["a", "b"], [0.1, 0.9], k=60)
    assert fusion["a"][2] == fusion["b"][2]
    assert order_of(fusion) == ["a", "b"]
    assert order_of(fuse_rrf_with_rerank(["b", "a"], ["b", "a"], [0.9, 0.1], k=60)) == ["b", "a"]


def test_an_empty_pool_gives_an_empty_result():
    assert fuse_rrf_with_rerank([], [], [], k=60) == {}


# ----------------------------------------------------------------- inside HybridRetriever.retrieve
@pytest.fixture()
def retriever(clauses, test_settings, fake_embedder, fake_reranker):
    store = VectorStore(test_settings.vector_db_dir, fake_embedder)
    store.index_clauses(clauses)
    return HybridRetriever(clauses, store, BM25Index(clauses), build_knowledge_graph(clauses),
                           fake_reranker, test_settings)


@pytest.mark.parametrize("mode", ["hybrid_graph_amendment_rerank", "hybrid_rerank"])
def test_reranked_results_carry_the_fusion_score_and_rank_components(retriever, mode):
    k = retriever.settings.rrf_k
    out = retriever.retrieve(QUERY, mode=mode, top_k=50)
    assert out.results
    scores = [r.score for r in out.results]
    assert scores == sorted(scores, reverse=True)
    for r in out.results:
        cs = r.component_scores
        assert "rerank" in cs and "rerank_rank" in cs             # raw cross-encoder score and its rank are kept
        assert ("rrf_rank" in cs) == ("rrf" in cs)                # an RRF rank exists exactly when there is an RRF score
        expected = 1.0 / (k + cs["rerank_rank"]) + (1.0 / (k + cs["rrf_rank"]) if "rrf_rank" in cs else 0.0)
        assert r.score == pytest.approx(expected)
    assert sorted(r.component_scores["rerank_rank"] for r in out.results) == list(range(1, len(out.results) + 1))


def test_the_cut_to_top_k_happens_after_the_fusion(retriever):
    full = retriever.retrieve(QUERY, mode="hybrid_rerank", top_k=50)
    short = retriever.retrieve(QUERY, mode="hybrid_rerank", top_k=3)
    assert [r.clause.clause_id for r in short.results] == [r.clause.clause_id for r in full.results][:3]


def test_a_top_hybrid_clause_that_the_cross_encoder_ranks_last_is_not_dropped_to_last(retriever, monkeypatch):
    plain = retriever.retrieve(QUERY, mode="hybrid", top_k=50).results
    assert len(plain) >= 3
    top_id = plain[0].clause.clause_id
    ranked_ids = [r.clause.clause_id for r in plain]
    # The cross-encoder agrees with hybrid retrieval for everything except the top clause, which it ranks last.
    scores = {cid: 100.0 - i for i, cid in enumerate(ranked_ids)}
    scores[top_id] = -1.0
    monkeypatch.setattr(retriever.reranker, "score",
                        lambda query, pool_clauses: [scores[c.clause_id] for c in pool_clauses])
    out = retriever.retrieve(QUERY, mode="hybrid_rerank", top_k=50).results
    by_id = {r.clause.clause_id: r for r in out}
    assert by_id[top_id].component_scores["rerank_rank"] == len(plain)     # last for the cross-encoder
    assert by_id[top_id].component_scores["rrf_rank"] == 1
    assert by_id[top_id].rank < len(plain)                                  # but not last after fusion


def test_graph_only_candidates_are_scored_without_an_rrf_part(clauses, test_settings, fake_embedder, fake_reranker,
                                                              monkeypatch):
    from src.knowledge_graph.graph_expansion import ExpansionCandidate
    # The fixture corpus is tiny, so a small first-stage pool (candidate_k=2) is needed for a clause to lie outside it.
    store = VectorStore(test_settings.vector_db_dir, fake_embedder)
    store.index_clauses(clauses)
    small = dataclasses.replace(test_settings, candidate_k=2)
    small_retriever = HybridRetriever(clauses, store, BM25Index(clauses), build_knowledge_graph(clauses),
                                      fake_reranker, small)
    pool = {r.clause.clause_id for r in small_retriever.retrieve(QUERY, mode="hybrid", top_k=500).results}
    outside = [cid for cid in small_retriever.clauses_by_id if cid not in pool]
    assert outside
    extra = outside[0]
    monkeypatch.setattr("src.retrieval.hybrid_search.expand_from_seeds",
                        lambda graph, seed_scores, query_entities=None, **kw: [ExpansionCandidate(extra, 1.0, ["test"])])
    out = small_retriever.retrieve(QUERY, mode="hybrid_graph_amendment_rerank", top_k=500).results
    added = next(r for r in out if r.clause.clause_id == extra)
    assert "rrf_rank" not in added.component_scores and "rerank_rank" in added.component_scores
    assert added.score == pytest.approx(1.0 / (small.rrf_k + added.component_scores["rerank_rank"]))
