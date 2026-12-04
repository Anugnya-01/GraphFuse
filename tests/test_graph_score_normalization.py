"""Graph scores are normalised to 0-1 per query, and graph/amendment signals never reorder the hybrid ranking.

Why: graph expansion adds scores over every seed and path (values such as 10.0), while the fused RRF score is
scaled to 0-1. The old blend `rrf + 0.5 * graph + 0.5 * amendment_flag` let those signals push weak candidates
above strong hybrid ones (the diagnostic showed this lowering MRR and nDCG).

Current rule for the modes WITHOUT the cross-encoder:
  * a clause already in the hybrid pool keeps exactly its normalised RRF score (same order as plain hybrid);
  * a clause added only by graph expansion or amendment links scores
        weakest_hybrid_score * (0.5 * graph_score + 0.5 * amendment_flag)
    so it ranks after every hybrid clause (at best it ties the weakest one, and hybrid wins the tie).
The reranked mode is separate: it orders by the cross-encoder score and is not affected by this rule.
"""
import dataclasses

import networkx as nx
import pytest

from src.knowledge_graph.graph_builder import build_knowledge_graph
from src.knowledge_graph.graph_expansion import ExpansionCandidate
from src.retrieval.bm25_search import BM25Index
from src.retrieval.hybrid_search import MODE_PRESETS, HybridRetriever
from src.retrieval.vector_search import VectorStore
from tests.conftest import ORIGINAL_DOC_ID

QUERIES = ["producer annual return CPCB", "recycler records waste compliance report",
           "environmental compensation penalty producer recycler", "EPR Certificate register"]
GRAPH_MODES = ["hybrid_graph", "hybrid_graph_amendment", "hybrid_graph_amendment_rerank"]
NO_GRAPH_MODES = ["vector", "bm25", "hybrid", "hybrid_amendment"]
PATCH_TARGET = "src.retrieval.hybrid_search.expand_from_seeds"


def make_retriever(clauses, settings, embedder, reranker, graph):
    store = VectorStore(settings.vector_db_dir, embedder)
    store.index_clauses(clauses)
    return HybridRetriever(clauses, store, BM25Index(clauses), graph, reranker, settings)


@pytest.fixture()
def retriever(clauses, test_settings, fake_embedder, fake_reranker):
    return make_retriever(clauses, test_settings, fake_embedder, fake_reranker, build_knowledge_graph(clauses))


@pytest.fixture()
def small_retriever(clauses, test_settings, fake_embedder, fake_reranker):
    """Like `retriever`, but each first-stage search returns only 2 clauses.

    The fixture corpus is tiny, so with the normal candidate_k every clause is already in the hybrid pool and
    graph/amendment "additions" could never be new. With candidate_k=2 several clauses lie outside the pool.
    """
    small = dataclasses.replace(test_settings, candidate_k=2)
    return make_retriever(clauses, small, fake_embedder, fake_reranker, build_knowledge_graph(clauses))


def outside_ids(retriever, count):
    """Clause ids that are NOT in the plain hybrid pool of QUERIES[0] (so graph/amendment would be adding them)."""
    pool = {r.clause.clause_id for r in retriever.retrieve(QUERIES[0], mode="hybrid", top_k=500).results}
    outside = [cid for cid in retriever.clauses_by_id if cid not in pool]
    assert len(outside) >= count
    return outside[:count]


def ref_id(clauses, ref):
    return next(c.clause_id for c in clauses if c.doc_id == ORIGINAL_DOC_ID and c.clause_ref == ref)


def fake_expansion(raw_by_id):
    """Replacement for expand_from_seeds that returns the given raw scores (best first)."""
    def _expand(graph, seed_scores, query_entities=None, **kwargs):
        ranked = sorted(raw_by_id.items(), key=lambda item: item[1], reverse=True)
        return [ExpansionCandidate(cid, score, ["test"]) for cid, score in ranked if cid not in seed_scores]
    return _expand


def non_seed_ids(retriever, count):
    """Clauses from the weak end of the plain hybrid ranking: never among the graph-expansion seeds (top 5)."""
    ranked = [r.clause.clause_id for r in retriever.retrieve(QUERIES[0], mode="hybrid", top_k=50).results]
    assert len(ranked) >= retriever.settings.graph_seed_k + count
    return ranked[-count:]


def graph_values(output):
    return [r.component_scores["graph"] for r in output.results if "graph" in r.component_scores]


# ----------------------------------------------------------------- normalised range, real fixture graph
@pytest.mark.parametrize("mode", GRAPH_MODES)
@pytest.mark.parametrize("query", QUERIES)
def test_normalised_graph_scores_stay_between_0_and_1(retriever, mode, query):
    out = retriever.retrieve(query, mode=mode, top_k=50)
    values = graph_values(out)
    assert values and all(0.0 <= v <= 1.0 for v in values)
    assert max(values) == pytest.approx(1.0)                      # the best graph candidate of the query is 1.0
    raw = [r.component_scores["graph_raw"] for r in out.results if "graph" in r.component_scores]
    ratios = {round(r / v, 9) for r, v in zip(raw, values)}
    assert len(ratios) == 1                                       # one divisor per query: raw / normalised is constant


def test_the_fixture_really_produces_raw_graph_scores_above_one(retriever):
    # Guards the test above: without normalisation these queries would have put values > 1 into the blend.
    raws = [r.component_scores["graph_raw"] for q in QUERIES
            for r in retriever.retrieve(q, mode="hybrid_graph", top_k=50).results if "graph_raw" in r.component_scores]
    assert max(raws) > 1.0


def test_normalisation_is_per_query(retriever):
    maxima = {q: max(r.component_scores["graph_raw"] for r in retriever.retrieve(q, mode="hybrid_graph", top_k=50).results
                     if "graph_raw" in r.component_scores) for q in QUERIES}
    assert len(set(round(v, 6) for v in maxima.values())) > 1     # the raw scale differs from query to query
    for q in QUERIES:
        assert max(graph_values(retriever.retrieve(q, mode="hybrid_graph", top_k=50))) == pytest.approx(1.0)


def test_normalisation_uses_the_candidates_that_are_kept_after_the_as_of_filter(retriever):
    out = retriever.retrieve(QUERIES[0], mode="hybrid_graph_amendment", top_k=50, as_of_year=2099)
    values = graph_values(out)
    assert all(not r.clause.is_amendment for r in out.results)    # the 2100 amendment is hidden
    assert values and all(0.0 <= v <= 1.0 for v in values) and max(values) == pytest.approx(1.0)


# ----------------------------------------------------------------- scale invariance and bounded influence
def test_ranking_does_not_depend_on_the_scale_of_the_raw_graph_scores(retriever, monkeypatch):
    a, b, c = non_seed_ids(retriever, 3)
    raw = {a: 3.0, b: 1.5, c: 0.75}

    def run(factor):
        monkeypatch.setattr(PATCH_TARGET, fake_expansion({cid: s * factor for cid, s in raw.items()}))
        out = retriever.retrieve(QUERIES[0], mode="hybrid_graph", top_k=50)
        assert len(graph_values(out)) == 3                         # the injected candidates really took part
        return [(r.clause.clause_id, round(r.score, 12)) for r in out.results]

    assert run(1) == run(7) == run(0.01)


def test_a_huge_raw_graph_score_can_no_longer_overwhelm_the_hybrid_ranking(retriever, clauses, monkeypatch):
    plain = retriever.retrieve(QUERIES[0], mode="hybrid", top_k=50)
    weakest = plain.results[-1].clause.clause_id
    monkeypatch.setattr(PATCH_TARGET, fake_expansion({weakest: 10.0}))          # old blend: 0.5 * 10.0 = 5.0 -> rank 1
    out = retriever.retrieve(QUERIES[0], mode="hybrid_graph", top_k=50)
    by_id = {r.clause.clause_id: r for r in out.results}
    assert weakest in by_id and "graph" in by_id[weakest].sources                  # the injected candidate took part
    assert by_id[weakest].component_scores["graph"] == 1.0 and by_id[weakest].component_scores["graph_raw"] == 10.0
    assert out.results[0].clause.clause_id == plain.results[0].clause.clause_id    # the best hybrid hit stays first
    # The clause is already in the hybrid pool, so it keeps exactly its normalised RRF score (no graph boost).
    max_rrf = max(r.component_scores["rrf"] for r in plain.results)
    assert by_id[weakest].score == pytest.approx(by_id[weakest].component_scores["rrf"] / max_rrf)
    assert [r.clause.clause_id for r in out.results] == [r.clause.clause_id for r in plain.results]
    assert all(r.score <= 1.0 + 1e-9 for r in out.results)                        # no boost can lift a score above 1


def test_normalised_values_for_known_raw_scores(retriever, monkeypatch):
    a, b, c = non_seed_ids(retriever, 3)
    monkeypatch.setattr(PATCH_TARGET, fake_expansion({a: 10.0, b: 5.0, c: 2.5}))
    out = retriever.retrieve(QUERIES[0], mode="hybrid_graph", top_k=50)
    got = {r.clause.clause_id: (r.component_scores["graph"], r.component_scores["graph_raw"])
           for r in out.results if "graph" in r.component_scores}
    assert got == {a: (1.0, 10.0), b: (0.5, 5.0), c: (0.25, 2.5)}


# ----------------------------------------------------------------- hybrid ranking is preserved
@pytest.mark.parametrize("mode", ["hybrid_amendment", "hybrid_graph", "hybrid_graph_amendment"])
@pytest.mark.parametrize("query", QUERIES)
def test_hybrid_clauses_keep_their_exact_hybrid_score_and_order(small_retriever, mode, query):
    plain = small_retriever.retrieve(query, mode="hybrid", top_k=50).results
    out = small_retriever.retrieve(query, mode=mode, top_k=50).results
    n = len(plain)
    assert len(out) >= n
    assert [(r.clause.clause_id, r.score) for r in out[:n]] == [(r.clause.clause_id, r.score) for r in plain]
    weakest = plain[-1].score
    assert all(r.score <= weakest for r in out[n:])               # additions never beat the weakest hybrid clause
    assert all("rrf" not in r.component_scores for r in out[n:])  # additions are exactly the clauses outside the pool


def test_large_graph_and_amendment_signals_cannot_lift_a_weak_hybrid_clause(retriever, monkeypatch):
    plain = retriever.retrieve(QUERIES[0], mode="hybrid", top_k=50).results
    assert len(plain) > retriever.settings.graph_seed_k          # so the last clause is not a graph seed
    weak = plain[-1].clause.clause_id
    monkeypatch.setattr(PATCH_TARGET, fake_expansion({weak: 100.0}))
    monkeypatch.setattr(retriever.amendments, "related", lambda cid: [weak] if cid == plain[0].clause.clause_id else [])
    out = retriever.retrieve(QUERIES[0], mode="hybrid_graph_amendment", top_k=50).results
    assert [r.clause.clause_id for r in out] == [r.clause.clause_id for r in plain]
    assert [r.score for r in out] == [r.score for r in plain]
    assert {"graph", "amendment"} <= set(out[-1].sources)         # the signals are recorded, just not used for ranking


# ----------------------------------------------------------------- added candidates
def test_a_graph_only_addition_scores_below_the_weakest_hybrid_clause(small_retriever, monkeypatch):
    (extra,) = outside_ids(small_retriever, 1)
    plain = small_retriever.retrieve(QUERIES[0], mode="hybrid", top_k=50).results
    weakest = plain[-1].score
    monkeypatch.setattr(PATCH_TARGET, fake_expansion({extra: 10.0}))        # graph score 10.0 -> normalised 1.0
    out = small_retriever.retrieve(QUERIES[0], mode="hybrid_graph", top_k=50).results
    assert [r.clause.clause_id for r in out[:-1]] == [r.clause.clause_id for r in plain]
    assert out[-1].clause.clause_id == extra
    assert out[-1].score == pytest.approx(weakest * 0.5)                    # weakest * (0.5 * 1.0 + 0.5 * 0)
    assert out[-1].score < weakest


def test_an_amendment_only_addition_scores_below_the_weakest_hybrid_clause(small_retriever, monkeypatch):
    (extra,) = outside_ids(small_retriever, 1)
    plain = small_retriever.retrieve(QUERIES[0], mode="hybrid", top_k=50).results
    seed = plain[0].clause.clause_id
    monkeypatch.setattr(small_retriever.amendments, "related", lambda cid: [extra] if cid == seed else [])
    out = small_retriever.retrieve(QUERIES[0], mode="hybrid_amendment", top_k=50).results
    assert [r.clause.clause_id for r in out[:-1]] == [r.clause.clause_id for r in plain]
    assert out[-1].clause.clause_id == extra
    assert out[-1].score == pytest.approx(plain[-1].score * 0.5)            # weakest * (0.5 * 0 + 0.5 * 1)
    assert out[-1].sources == ["amendment"]
    assert any(n.startswith("Linked by amendment to") for n in out[-1].notes)


def test_added_candidates_are_ordered_by_their_graph_and_amendment_strength(small_retriever, monkeypatch):
    a, b, c = outside_ids(small_retriever, 3)
    plain = small_retriever.retrieve(QUERIES[0], mode="hybrid", top_k=50).results
    weakest = plain[-1].score
    seed = plain[0].clause.clause_id
    monkeypatch.setattr(PATCH_TARGET, fake_expansion({b: 10.0, c: 2.5, a: 5.0}))   # normalised: b 1.0, a 0.5, c 0.25
    monkeypatch.setattr(small_retriever.amendments, "related", lambda cid: [c] if cid == seed else [])
    out = small_retriever.retrieve(QUERIES[0], mode="hybrid_graph_amendment", top_k=50).results
    added = out[len(plain):]
    # b: 0.5*1.0 = 0.5   c: 0.5*0.25 + 0.5 = 0.625   a: 0.5*0.5 = 0.25
    assert [r.clause.clause_id for r in added] == [c, b, a]
    assert [r.score for r in added] == [pytest.approx(weakest * v) for v in (0.625, 0.5, 0.25)]


def test_the_score_of_added_candidates_does_not_depend_on_the_raw_graph_scale(small_retriever, monkeypatch):
    a, b = outside_ids(small_retriever, 2)

    def run(factor):
        monkeypatch.setattr(PATCH_TARGET, fake_expansion({a: 8.0 * factor, b: 2.0 * factor}))
        out = small_retriever.retrieve(QUERIES[0], mode="hybrid_graph", top_k=50).results
        return [(r.clause.clause_id, round(r.score, 12)) for r in out]

    assert run(1) == run(9) == run(0.01)


def test_an_addition_with_the_maximum_boost_ties_the_weakest_hybrid_clause_but_ranks_after_it(small_retriever, monkeypatch):
    (extra,) = outside_ids(small_retriever, 1)
    plain = small_retriever.retrieve(QUERIES[0], mode="hybrid", top_k=50).results
    seed = plain[0].clause.clause_id
    monkeypatch.setattr(PATCH_TARGET, fake_expansion({extra: 3.0}))          # graph 1.0 and amendment flag: factor 1.0
    monkeypatch.setattr(small_retriever.amendments, "related", lambda cid: [extra] if cid == seed else [])
    out = small_retriever.retrieve(QUERIES[0], mode="hybrid_graph_amendment", top_k=50).results
    assert out[-1].clause.clause_id == extra
    assert out[-1].score == pytest.approx(plain[-1].score)                   # a tie with the weakest hybrid clause
    assert out[-1].score <= plain[-1].score + 1e-12                          # but never above it
    assert [r.clause.clause_id for r in out[:-1]] == [r.clause.clause_id for r in plain]


# ----------------------------------------------------------------- ties
def test_tied_hybrid_scores_keep_their_order_and_additions_stay_behind(small_retriever, monkeypatch):
    # Make every fused score identical so the whole hybrid pool is one big tie.
    tie_all = lambda rankings, k=60: {cid: 1.0 for ids in rankings.values() for cid in ids}
    monkeypatch.setattr("src.retrieval.hybrid_search.reciprocal_rank_fusion", tie_all)
    (extra,) = outside_ids(small_retriever, 1)
    plain = small_retriever.retrieve(QUERIES[0], mode="hybrid", top_k=50).results
    assert len({r.score for r in plain}) == 1                                # really all tied
    seed = plain[0].clause.clause_id
    monkeypatch.setattr(PATCH_TARGET, fake_expansion({extra: 5.0}))
    monkeypatch.setattr(small_retriever.amendments, "related", lambda cid: [extra] if cid == seed else [])
    out = small_retriever.retrieve(QUERIES[0], mode="hybrid_graph_amendment", top_k=50).results
    assert [r.clause.clause_id for r in out[:-1]] == [r.clause.clause_id for r in plain]   # tie order unchanged
    assert out[-1].clause.clause_id == extra and out[-1].score == pytest.approx(1.0)       # ties, but stays last


# ----------------------------------------------------------------- empty hybrid pool
def test_an_empty_hybrid_pool_gives_no_results_and_no_error(retriever, monkeypatch):
    from src.retrieval.hybrid_search import RetrievalConfig

    def boom(*args, **kwargs):
        raise AssertionError("graph expansion needs seeds, so it must not run on an empty hybrid pool")
    monkeypatch.setattr(PATCH_TARGET, boom)
    config = RetrievalConfig(use_vector=False, use_bm25=False, use_graph=True, use_amendment=True)
    out = retriever.retrieve(QUERIES[0], config=config, top_k=50)
    assert out.results == [] and out.warnings


# ----------------------------------------------------------------- metadata is kept
def test_metadata_is_kept_for_a_clause_added_by_graph_and_amendment(small_retriever, monkeypatch):
    (extra,) = outside_ids(small_retriever, 1)
    plain = small_retriever.retrieve(QUERIES[0], mode="hybrid", top_k=50).results
    seed = plain[0].clause.clause_id
    monkeypatch.setattr(PATCH_TARGET, fake_expansion({extra: 4.0}))
    monkeypatch.setattr(small_retriever.amendments, "related", lambda cid: [extra] if cid == seed else [])
    out = small_retriever.retrieve(QUERIES[0], mode="hybrid_graph_amendment", top_k=50).results
    added = next(r for r in out if r.clause.clause_id == extra)
    assert set(added.sources) == {"graph", "amendment"}
    assert added.component_scores["graph"] == 1.0 and added.component_scores["graph_raw"] == 4.0
    assert "rrf" not in added.component_scores
    assert "test" in added.notes and any(n.startswith("Linked by amendment to") for n in added.notes)


def test_metadata_is_kept_for_a_clause_that_hybrid_retrieval_already_found(retriever, monkeypatch):
    (inside,) = non_seed_ids(retriever, 1)          # in the hybrid pool, but not a graph seed
    monkeypatch.setattr(PATCH_TARGET, fake_expansion({inside: 2.0}))
    out = retriever.retrieve(QUERIES[0], mode="hybrid_graph", top_k=50).results
    kept = next(r for r in out if r.clause.clause_id == inside)
    assert "graph" in kept.sources and {"vector", "bm25"} & set(kept.sources)
    assert kept.component_scores["graph"] == 1.0 and kept.component_scores["graph_raw"] == 2.0
    assert kept.component_scores["rrf"] > 0 and "test" in kept.notes


# ----------------------------------------------------------------- no graph candidates
@pytest.mark.parametrize("graph_mode,plain_mode", [("hybrid_graph", "hybrid"), ("hybrid_graph_amendment", "hybrid_amendment")])
def test_no_graph_candidates_gives_no_graph_scores_and_no_error(clauses, test_settings, fake_embedder, fake_reranker, graph_mode, plain_mode):
    retriever = make_retriever(clauses, test_settings, fake_embedder, fake_reranker, nx.MultiDiGraph())   # nothing to expand
    out = retriever.retrieve(QUERIES[0], mode=graph_mode, top_k=50)
    assert out.results and graph_values(out) == []
    assert not any("graph" in r.sources or "graph_raw" in r.component_scores for r in out.results)
    plain = retriever.retrieve(QUERIES[0], mode=plain_mode, top_k=50)
    assert [(r.clause.clause_id, r.score) for r in out.results] == [(r.clause.clause_id, r.score) for r in plain.results]


def test_an_empty_expansion_result_is_handled(retriever, monkeypatch):
    monkeypatch.setattr(PATCH_TARGET, lambda *args, **kwargs: [])
    out = retriever.retrieve(QUERIES[0], mode="hybrid_graph", top_k=50)
    plain = retriever.retrieve(QUERIES[0], mode="hybrid", top_k=50)
    assert graph_values(out) == [] and [r.clause.clause_id for r in out.results] == [r.clause.clause_id for r in plain.results]


def test_expansion_scores_of_zero_do_not_cause_a_division_by_zero(retriever, monkeypatch):
    (weakest,) = non_seed_ids(retriever, 1)
    monkeypatch.setattr(PATCH_TARGET, fake_expansion({weakest: 0.0}))
    out = retriever.retrieve(QUERIES[0], mode="hybrid_graph", top_k=50)
    assert graph_values(out) == [0.0]


# ----------------------------------------------------------------- graph scoring stays off without graph retrieval
@pytest.mark.parametrize("mode", NO_GRAPH_MODES)
def test_modes_without_graph_retrieval_never_use_graph_scoring(retriever, mode, monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("graph expansion must not run in this mode")
    monkeypatch.setattr(PATCH_TARGET, boom)
    assert MODE_PRESETS[mode].use_graph is False
    for query in QUERIES:
        out = retriever.retrieve(query, mode=mode, top_k=50)
        assert out.results and "graph" not in out.timings
        assert not any("graph" in r.sources or {"graph", "graph_raw"} & set(r.component_scores) for r in out.results)


def test_the_reranked_mode_ignores_the_graph_blend_and_uses_rank_fusion(retriever, monkeypatch):
    a, b = non_seed_ids(retriever, 2)

    def run(factor):
        monkeypatch.setattr(PATCH_TARGET, fake_expansion({a: 4.0 * factor, b: 2.0 * factor}))
        out = retriever.retrieve(QUERIES[0], mode="hybrid_graph_amendment_rerank", top_k=50)
        assert len(graph_values(out)) == 2
        return [(r.clause.clause_id, r.score) for r in out.results]

    assert run(1) == run(25)
    out = retriever.retrieve(QUERIES[0], mode="hybrid_graph_amendment_rerank", top_k=50)
    k = retriever.settings.rrf_k
    for r in out.results:                  # score = 1/(k+rrf_rank) + 1/(k+rerank_rank); no RRF part for additions
        expected = 1.0 / (k + r.component_scores["rerank_rank"])
        if "rrf_rank" in r.component_scores:
            expected += 1.0 / (k + r.component_scores["rrf_rank"])
        assert r.score == pytest.approx(expected)