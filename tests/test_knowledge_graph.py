"""Tests for entity extraction, graph construction, expansion and visualisation."""
import pytest

from src.knowledge_graph.entity_extractor import EntityExtractor
from src.knowledge_graph.graph_builder import (
    build_knowledge_graph, clause_node, entity_node, graph_stats, load_graph, rule_node, save_graph,
)
from src.knowledge_graph.graph_expansion import expand_from_seeds
from src.knowledge_graph.graph_visualizer import VIEWS, build_view_graph, render_pyvis_html
from tests.conftest import AMENDMENT_DOC_ID, ORIGINAL_DOC_ID


def cid(clauses, doc_id, ref):
    return [c.clause_id for c in clauses if c.doc_id == doc_id and c.clause_ref == ref][0]


SENTENCE = ("Every producer shall register with the CPCB and obtain an EPR Certificate. "
            "A recycler shall submit a compliance report to the CPCB under rule 4.")


def test_entities_are_found_in_order():
    extractor = EntityExtractor()
    assert extractor.extract_entities(SENTENCE) == [
        "Producer", "CPCB", "EPR Certificate", "Recycler", "Compliance"]


def test_longest_phrase_wins_over_shorter_one():
    entities = EntityExtractor().extract_entities("The EPR Certificate is issued by the CPCB.")
    assert "EPR Certificate" in entities and "EPR" not in entities


def test_relations_use_trigger_words_and_types():
    relations = {(r.source, r.target): r.relation for r in EntityExtractor().extract_relations(SENTENCE)}
    assert relations[("Producer", "CPCB")] == "REGISTERS_WITH"
    assert relations[("Recycler", "CPCB")] == "REPORTS_TO"
    assert relations[("Producer", "EPR Certificate")] == "OBLIGATED_TO"


def test_relations_only_link_entities_in_the_same_sentence():
    pairs = {(r.source, r.target) for r in EntityExtractor().extract_relations(SENTENCE)}
    assert ("Producer", "Recycler") not in pairs     # different sentences


def test_rule_references():
    assert EntityExtractor.extract_rule_references("see rule 4 and Schedule I") == ["4", "Schedule I"]


def test_no_entities_in_plain_text():
    assert EntityExtractor().extract_entities("Nothing relevant appears here.") == []


@pytest.fixture()
def graph(clauses):
    return build_knowledge_graph(clauses)


def test_graph_has_expected_structure(graph, clauses):
    rule3 = rule_node(ORIGINAL_DOC_ID, "3")
    c31 = clause_node(cid(clauses, ORIGINAL_DOC_ID, "Rule 3(1)"))
    c32 = clause_node(cid(clauses, ORIGINAL_DOC_ID, "Rule 3(2)"))
    item2 = clause_node(cid(clauses, AMENDMENT_DOC_ID, "Amendment item 2"))
    assert graph.has_edge(c31, rule3, key="PART_OF")
    assert graph.has_edge(item2, rule3, key="AMENDS")
    # Rule 3(2) says "subject to rule 4" -> cross reference to rule 4 of the same document.
    assert graph.has_edge(c32, rule_node(ORIGINAL_DOC_ID, "4"), key="REFERS_TO")
    assert graph.has_edge(c31, entity_node("Producer"), key="MENTIONS")
    assert graph.has_edge(entity_node("Producer"), entity_node("CPCB"), key="REGISTERS_WITH")


def test_relation_edges_remember_their_evidence_clauses(graph, clauses):
    data = graph[entity_node("Producer")][entity_node("CPCB")]["REGISTERS_WITH"]
    assert cid(clauses, ORIGINAL_DOC_ID, "Rule 3(1)") in data["clause_ids"]


def test_amendment_only_targets_documents_named_in_manifest(clauses):
    # Pretend the amendment names a different document: no AMENDS edge may be created.
    for clause in clauses:
        if clause.is_amendment:
            clause.amends_document_ids = ["some_other_document"]
    graph = build_knowledge_graph(clauses)
    assert not any(key == "AMENDS" for _, _, key in graph.edges(keys=True))
    assert graph.graph["unresolved_amendment_targets"] > 0


def test_graph_stats(graph, clauses):
    stats = graph_stats(graph)
    assert stats["node_types"]["clause"] == len(clauses)
    assert stats["edge_types"]["PART_OF"] > 0 and stats["nodes"] == graph.number_of_nodes()


def test_save_and_load_round_trip(graph, tmp_path):
    path = tmp_path / "g.json"
    save_graph(graph, path)
    loaded = load_graph(path)
    assert loaded.number_of_nodes() == graph.number_of_nodes()
    assert loaded.number_of_edges() == graph.number_of_edges()
    assert loaded.graph["unresolved_amendment_targets"] == graph.graph["unresolved_amendment_targets"]


def test_load_missing_graph_gives_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="build_knowledge_graph"):
        load_graph(tmp_path / "missing.json")


def test_expansion_finds_amendment_and_sibling_but_not_the_seed(graph, clauses):
    seed = cid(clauses, ORIGINAL_DOC_ID, "Rule 3(1)")
    found = {c.clause_id: c for c in expand_from_seeds(graph, {seed: 1.0}, max_hops=2)}
    assert seed not in found
    assert cid(clauses, AMENDMENT_DOC_ID, "Amendment item 2") in found     # amends rule 3
    assert cid(clauses, ORIGINAL_DOC_ID, "Rule 3(2)") in found             # same rule
    assert all(c.score > 0 and c.reasons for c in found.values())


def test_expansion_follows_cross_references(graph, clauses):
    seed = cid(clauses, ORIGINAL_DOC_ID, "Rule 3(2)")     # refers to rule 4
    found = {c.clause_id for c in expand_from_seeds(graph, {seed: 1.0}, max_hops=2)}
    assert cid(clauses, ORIGINAL_DOC_ID, "Rule 4") in found


def test_expansion_respects_limit_and_unknown_seeds(graph, clauses):
    seed = cid(clauses, ORIGINAL_DOC_ID, "Rule 3(1)")
    assert len(expand_from_seeds(graph, {seed: 1.0}, max_candidates=1)) == 1
    assert expand_from_seeds(graph, {"does-not-exist": 1.0}) == []


def test_hub_entities_are_not_used_for_expansion(graph, clauses):
    # With a tiny hub threshold every entity counts as a hub, so only structural links remain.
    seed = cid(clauses, ORIGINAL_DOC_ID, "Rule 4")
    with_hubs = expand_from_seeds(graph, {seed: 1.0}, max_hops=2, max_candidates=50, hub_fraction=1.0)
    without = expand_from_seeds(graph, {seed: 1.0}, max_hops=2, max_candidates=50, hub_fraction=0.0)
    assert len(without) < len(with_hubs)


def test_query_entities_act_as_extra_seeds(graph, clauses):
    found = expand_from_seeds(graph, {}, query_entities=["EPR Certificate"], max_hops=1, hub_fraction=1.0)
    assert cid(clauses, ORIGINAL_DOC_ID, "Rule 3(1)") in {c.clause_id for c in found}


@pytest.mark.parametrize("view", VIEWS)
def test_each_view_renders_html(graph, clauses, view):
    highlight = [cid(clauses, ORIGINAL_DOC_ID, "Rule 3(1)")]
    view_graph = build_view_graph(graph, view, highlight)
    assert view_graph.number_of_nodes() > 0
    html = render_pyvis_html(view_graph, highlight, height_px=400)
    assert "<html" in html.lower() and "vis" in html.lower()


def test_unknown_view_raises(graph):
    with pytest.raises(ValueError, match="Unknown view"):
        build_view_graph(graph, "everything")


def test_max_nodes_is_enforced(graph):
    small = build_view_graph(graph, "entities+rules", max_nodes=4)
    assert small.number_of_nodes() <= 4
