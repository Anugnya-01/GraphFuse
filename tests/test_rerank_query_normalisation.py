"""The cross-encoder may see a simplified question; every other stage must keep the original one.

normalise_rerank_query() drops a leading "Under <document name>," framing phrase. It is switched off by default
(Settings.rerank_query_normalisation = False) until its effect has been evaluated.
"""
import dataclasses

import pytest

from config.settings import Settings
from src.knowledge_graph.graph_builder import build_knowledge_graph
from src.retrieval.bm25_search import BM25Index
from src.retrieval.hybrid_search import _KEEP_PHRASE, HybridRetriever, normalise_rerank_query
from src.retrieval.vector_search import VectorStore

Q001_STYLE = ("Under the original E-Waste (Management) Rules, 2022, what is the first registration-related "
              "obligation imposed on a manufacturer?")
FIXTURE_QUERY = "Under the original Test Fixture Rules, 2099, what must a producer file annually with the CPCB?"


# ----------------------------------------------------------------- the helper
def test_a_leading_document_phrase_is_removed_and_the_rest_is_capitalised():
    assert normalise_rerank_query(Q001_STYLE) == (
        "What is the first registration-related obligation imposed on a manufacturer?")


@pytest.mark.parametrize("query,expected", [
    # commas inside the document name ("... Rules, 2022,")
    ("Under the Foo Bar Rules, 2022, which entities must register annually?",
     "Which entities must register annually?"),
    # no comma between the name and the year
    ("According to the E-Waste (Management) Rules 2022, what must a producer do?",
     "What must a producer do?"),
    # other opening words and leading whitespace
    ("  Pursuant to the Test Rules, 2099, who must keep records of waste?", "Who must keep records of waste?"),
    ("As per the Sample Regulations, how often must a recycler report to the board?",
     "How often must a recycler report to the board?"),
])
def test_internal_commas_and_other_openers_are_handled(query, expected):
    assert normalise_rerank_query(query) == expected


@pytest.mark.parametrize("query", [
    "Under the 2023 amendment, what was inserted after rule 4?",                 # amendment reference
    "Under the Test Fixture (Amendment) Rules, 2100, what was changed for producers?",
    "Under the amended rules, what must a producer file each year?",
    "Under the July 2023 notification, what changed for producers and recyclers?",   # month + notification
    "Under the notification dated 2nd February, what must a recycler submit?",
])
def test_amendment_and_date_references_are_kept(query):
    assert normalise_rerank_query(query) == query


@pytest.mark.parametrize("query", [
    "Under Rule 9(4), what must a producer submit each year?",                   # rule reference
    "Under rule 4A, which records must a recycler keep for how long?",
    "Under sub-rule (2), what must the producer file with the CPCB?",
    "Under Schedule I, what items are listed for the producer?",
    "In terms of rule 5, what penalty is payable by a recycler?",
])
def test_rule_and_schedule_references_are_kept(query):
    assert normalise_rerank_query(query) == query


def test_an_alphanumeric_rule_reference_is_kept():
    # Regression: "rule 4A" used to be stripped, because the closing \b found no word boundary between "4" and "A".
    query = "Under rule 4A, which records must a recycler keep for how long?"
    assert normalise_rerank_query(query) == query


@pytest.mark.parametrize("phrase", [
    "rule 4A", "Rule 4A", "RULE 4a", "Rule 9", "Rule 9(4)", "Rule 123", "rule 4AA", "Rules 5 and 9", "the rule 7(1)(b)",
])
def test_rule_numbers_are_protected(phrase):
    assert _KEEP_PHRASE.search(phrase)


@pytest.mark.parametrize("phrase", [
    "Rules 2022", "Rules, 2022", "the E-Waste (Management) Rules 2022", "Rule 2022", "the original Rules 1999",
])
def test_four_digit_years_are_not_mistaken_for_rule_numbers(phrase):
    assert not _KEEP_PHRASE.search(phrase)


def test_a_document_name_ending_in_a_year_is_still_removed():
    assert normalise_rerank_query("Under the E-Waste (Management) Rules 2022, what must a producer file each year?") == (
        "What must a producer file each year?")


@pytest.mark.parametrize("query", ["Under the rules, what is it?", "Under the Act, who is it?"])
def test_a_query_that_would_become_too_short_is_left_alone(query):
    assert normalise_rerank_query(query) == query


@pytest.mark.parametrize("query", [
    "What must a manufacturer do first regarding registration?",
    "Who must register on the portal?",
    "What does the rule say, under the E-Waste Rules, 2022, about returns for a producer?",   # not at the start
    "Under the rules a producer must register, correct?",                                     # no comma + question word
    "Under the Foo Rules, 2022, a producer must register with the board.",                    # not a question
    "",
    "   ",
])
def test_queries_without_a_leading_document_phrase_are_unchanged(query):
    assert normalise_rerank_query(query) == query


def test_normalising_twice_changes_nothing_more():
    once = normalise_rerank_query(Q001_STYLE)
    assert normalise_rerank_query(once) == once


def test_the_switch_is_off_by_default():
    assert Settings().rerank_query_normalisation is False


# ----------------------------------------------------------------- inside HybridRetriever.retrieve
def make_retriever(clauses, settings, embedder, reranker):
    store = VectorStore(settings.vector_db_dir, embedder)
    store.index_clauses(clauses)
    return HybridRetriever(clauses, store, BM25Index(clauses), build_knowledge_graph(clauses), reranker, settings)


def spy_on_queries(retriever, monkeypatch):
    """Record the query received by every stage that takes one (the real methods still run)."""
    seen = {"vector": [], "bm25": [], "entities": [], "rerank": []}

    def wrap(owner, name, key):
        original = getattr(owner, name)

        def spy(query, *args, **kwargs):
            seen[key].append(query)
            return original(query, *args, **kwargs)
        monkeypatch.setattr(owner, name, spy)

    wrap(retriever.vector_store, "search", "vector")
    wrap(retriever.bm25_index, "search", "bm25")
    wrap(retriever, "_query_entities", "entities")
    wrap(retriever.reranker, "score", "rerank")
    return seen


@pytest.mark.parametrize("mode", ["hybrid_graph_amendment_rerank", "hybrid_rerank"])
def test_only_the_reranker_receives_the_normalised_query(clauses, test_settings, fake_embedder, fake_reranker,
                                                         monkeypatch, mode):
    settings = dataclasses.replace(test_settings, rerank_query_normalisation=True)
    retriever = make_retriever(clauses, settings, fake_embedder, fake_reranker)
    seen = spy_on_queries(retriever, monkeypatch)
    expected = normalise_rerank_query(FIXTURE_QUERY)
    assert expected != FIXTURE_QUERY                                   # the test really exercises a change

    out = retriever.retrieve(FIXTURE_QUERY, mode=mode, top_k=8)

    assert out.results
    assert seen["rerank"] == [expected] and out.rerank_query == expected
    assert seen["vector"] == [FIXTURE_QUERY]                           # original question everywhere else
    assert seen["bm25"] == [FIXTURE_QUERY]
    if mode == "hybrid_graph_amendment_rerank":                        # graph entity extraction only runs with graph
        assert seen["entities"] == [FIXTURE_QUERY]


def test_with_the_switch_off_the_reranker_receives_the_original_query(clauses, test_settings, fake_embedder,
                                                                      fake_reranker, monkeypatch):
    retriever = make_retriever(clauses, test_settings, fake_embedder, fake_reranker)      # default: switch off
    seen = spy_on_queries(retriever, monkeypatch)
    out = retriever.retrieve(FIXTURE_QUERY, mode="hybrid_graph_amendment_rerank", top_k=8)
    assert seen["rerank"] == [FIXTURE_QUERY] and out.rerank_query == FIXTURE_QUERY


def test_the_switch_changes_nothing_for_a_query_without_a_leading_phrase(clauses, test_settings, fake_embedder,
                                                                          fake_reranker):
    query = "What must a producer file annually with the CPCB?"
    off = make_retriever(clauses, test_settings, fake_embedder, fake_reranker).retrieve(
        query, mode="hybrid_graph_amendment_rerank", top_k=8)
    on_settings = dataclasses.replace(test_settings, rerank_query_normalisation=True)
    on = make_retriever(clauses, on_settings, fake_embedder, fake_reranker).retrieve(
        query, mode="hybrid_graph_amendment_rerank", top_k=8)
    assert [(r.clause.clause_id, r.score) for r in on.results] == [(r.clause.clause_id, r.score) for r in off.results]
    assert on.rerank_query == off.rerank_query == query


@pytest.mark.parametrize("mode", ["hybrid", "hybrid_graph_amendment"])
def test_modes_without_a_reranker_never_set_a_rerank_query(clauses, test_settings, fake_embedder, fake_reranker, mode):
    settings = dataclasses.replace(test_settings, rerank_query_normalisation=True)
    out = make_retriever(clauses, settings, fake_embedder, fake_reranker).retrieve(FIXTURE_QUERY, mode=mode, top_k=8)
    assert out.results and out.rerank_query == ""