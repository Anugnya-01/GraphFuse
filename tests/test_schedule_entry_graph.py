"""Schedule II entry nodes in the knowledge graph (Phase 1: recorded in the graph, ignored by graph expansion).

January 2023 (G.S.R. 61(E)) item 2 inserts entries 36 and 37 into Schedule II; July 2023 (G.S.R. 534(E)) item 7
omits entry 37. The graph records this as:

    entry:ewaste_rules_2022:Schedule II:36 / :37          node_type "schedule_entry"
    entry  --PART_OF-->        rule:ewaste_rules_2022:Schedule II
    January item 2 --INSERTS_ENTRY--> entry 36, entry 37
    July item 7    --OMITS_ENTRY-->   entry 37          (the same node; nothing is ever deleted)

The operation edges carry operation, document_date, document_year and doc_id of the amending notification.
Nothing else about the graph may change, and graph expansion must not walk the new edges.
"""
import copy
import dataclasses
import json
from pathlib import Path

import networkx as nx
import pytest

from config.settings import settings
from src.ingestion.clause_parser import find_schedule_entry_operations, parse_document
from src.ingestion.pdf_extractor import PageText
from src.ingestion.text_cleaner import clean_pages
from src.knowledge_graph.graph_builder import (
    SCHEDULE_ENTRY, STRUCTURAL_EDGE_TYPES, build_knowledge_graph, clause_node, graph_stats, load_graph, rule_node,
    save_graph, schedule_entry_node,
)
from src.knowledge_graph.graph_expansion import EDGE_WEIGHTS, expand_from_seeds
from src.pipeline import load_clauses
from src.schemas import AmendmentOperation, Clause, DocumentInfo
from tests.real_july2023_amendment import PAGES as JULY_PAGES
from tests.test_amendment_operations import JAN_DOC, jan_clauses     # the real January text, parsed

ORIGINAL_DOC = "ewaste_rules_2022"
JULY_DOC = "ewaste_amendment_2023_jul"
ORIGINAL_NAME = "E-Waste (Management) Rules, 2022"
SCHEDULE_II = rule_node(ORIGINAL_DOC, "Schedule II")
ENTRY_36 = schedule_entry_node(ORIGINAL_DOC, "Schedule II", 36)
ENTRY_37 = schedule_entry_node(ORIGINAL_DOC, "Schedule II", 37)
JAN_ITEM_2 = clause_node(f"{JAN_DOC}::amendment_item_2")
JULY_ITEM_7 = clause_node(f"{JULY_DOC}::amendment_item_7")
OPERATION_EDGES = ("INSERTS_ENTRY", "OMITS_ENTRY")
ENTRY_NODE_KEYS = {"node_type", "label", "doc_id", "document_name", "schedule", "entry_number", "schedule_node"}
OPERATION_EDGE_KEYS = {"weight", "operation", "document_date", "document_year", "doc_id"}
EXPECTED_NEW_EDGES = {
    (ENTRY_36, SCHEDULE_II, "PART_OF"), (ENTRY_37, SCHEDULE_II, "PART_OF"),
    (JAN_ITEM_2, ENTRY_36, "INSERTS_ENTRY"), (JAN_ITEM_2, ENTRY_37, "INSERTS_ENTRY"),
    (JULY_ITEM_7, ENTRY_37, "OMITS_ENTRY"),
}


# ------------------------------------------------------------------------------------------------ helpers
def original_clauses(doc_id=ORIGINAL_DOC, name=ORIGINAL_NAME):
    info = DocumentInfo(doc_id=doc_id, document_name=name, file_name=f"{doc_id}.pdf", document_year=2022)
    return parse_document(info, [PageText(1, "1. Short title. - (1) These rules apply.\n"
                                             "5. Duties of maker. - (1) A maker shall act.\nSCHEDULE - II\nItem A\nItem B")])


def july_clauses():
    cleaned = clean_pages([PageText(n, text) for n, text in JULY_PAGES])
    info = DocumentInfo(doc_id=JULY_DOC, document_name="E-Waste (Management) Second Amendment Rules, 2023",
                        file_name=f"{JULY_DOC}.pdf", document_date="2023-07-24", document_year=2023,
                        is_amendment=True, amends_document_ids=[ORIGINAL_DOC])
    return parse_document(info, cleaned)


def stripped(clauses):
    """The same clauses without any amendment_operations: what the graph builder saw before this feature."""
    return [dataclasses.replace(c, amendment_operations=[]) for c in clauses]


def instruction(clause_id, operations, amends=(ORIGINAL_DOC,), doc_id="amendment_x", date="2024-05-01", year=2024):
    """A hand-built amendment instruction clause (no parsing involved)."""
    return Clause(clause_id=clause_id, doc_id=doc_id, document_name="Test Amendment Rules", document_date=date,
                  document_year=year, is_amendment=True, clause_ref="Amendment item 2", text="In Schedule-II ...",
                  page_start=1, page_end=1, amends_document_ids=list(amends), amendment_operations=list(operations))


def op(operation, entries, schedule="Schedule II", target_type="schedule_entry"):
    return AmendmentOperation(operation, target_type, schedule, list(entries))


def entry_nodes(graph):
    return sorted(n for n, d in graph.nodes(data=True) if d["node_type"] == SCHEDULE_ENTRY)


def edges_of(graph, *keys):
    return sorted((u, v, k) for u, v, k in graph.edges(keys=True) if k in keys)


def all_edges(graph):
    return {(u, v, k): d for u, v, k, d in graph.edges(keys=True, data=True)}


def history(graph, entry):
    """(document_date, operation, instruction clause node) of every operation on an entry, oldest first."""
    events = [(d["document_date"], d["operation"], u) for u, _, k, d in graph.in_edges(entry, keys=True, data=True)
              if k in OPERATION_EDGES]
    return sorted(events)


def expansions(graph, clauses, hops):
    return {c.clause_id: [(x.clause_id, round(x.score, 9)) for x in
                          expand_from_seeds(graph, {c.clause_id: 1.0}, max_hops=hops, max_candidates=1000)]
            for c in clauses}


# ------------------------------------------------------------------------------------------------ fixtures
@pytest.fixture(scope="module")
def corpus():
    return original_clauses() + jan_clauses() + july_clauses()


@pytest.fixture(scope="module")
def graph(corpus):
    return build_knowledge_graph(corpus)


@pytest.fixture(scope="module")
def baseline(corpus):
    return build_knowledge_graph(stripped(corpus))


@pytest.fixture(scope="module")
def real_clauses():
    """The real corpus (data/processed/clauses.json), with the schedule-entry operations read from the clause texts
    when the file was written before that metadata existed. Skipped when the data file is not there."""
    if not settings.clauses_path.is_file():
        pytest.skip(f"{settings.clauses_path} not found")
    return [c if c.amendment_operations or not (c.is_amendment and not c.schedule)
            else dataclasses.replace(c, amendment_operations=find_schedule_entry_operations(c.text))
            for c in load_clauses()]


@pytest.fixture(scope="module")
def real_graph(real_clauses):
    return build_knowledge_graph(real_clauses)


@pytest.fixture(scope="module")
def real_baseline(real_clauses):
    return build_knowledge_graph(stripped(real_clauses))


# ------------------------------------------------------------------------------------------------ 1. January insertion
def test_january_inserts_entries_36_and_37_into_the_original_schedule_ii(graph):
    assert entry_nodes(graph) == [ENTRY_36, ENTRY_37]
    assert ENTRY_37 == "entry:ewaste_rules_2022:Schedule II:37"
    for entry, number in ((ENTRY_36, 36), (ENTRY_37, 37)):
        assert graph.nodes[entry] == {
            "node_type": "schedule_entry", "label": f"{ORIGINAL_NAME}: Schedule II S.No. {number}",
            "doc_id": ORIGINAL_DOC, "document_name": ORIGINAL_NAME, "schedule": "Schedule II",
            "entry_number": number, "schedule_node": SCHEDULE_II}
        assert edges_of(graph.subgraph([entry, SCHEDULE_II]), "PART_OF") == [(entry, SCHEDULE_II, "PART_OF")]
        assert graph.edges[JAN_ITEM_2, entry, "INSERTS_ENTRY"] == {
            "weight": 1.0, "operation": "INSERT", "document_date": "2023-01-30", "document_year": 2023, "doc_id": JAN_DOC}
    assert edges_of(graph, "INSERTS_ENTRY") == [(JAN_ITEM_2, ENTRY_36, "INSERTS_ENTRY"),
                                                (JAN_ITEM_2, ENTRY_37, "INSERTS_ENTRY")]
    assert not graph.has_node(schedule_entry_node(ORIGINAL_DOC, "Schedule II", 35))


def test_no_entry_nodes_exist_for_entries_nobody_inserts_or_omits(graph):
    assert [graph.nodes[n]["entry_number"] for n in entry_nodes(graph)] == [36, 37]      # nothing for 1-35
    assert all(graph.nodes[n]["entry_number"] >= 36 for n in entry_nodes(graph))


def test_entry_nodes_and_operation_edges_carry_no_invented_content(graph):
    for entry in entry_nodes(graph):
        assert set(graph.nodes[entry]) == ENTRY_NODE_KEYS         # no text, no status, no effective date
    for _, _, key, data in graph.edges(keys=True, data=True):
        if key in OPERATION_EDGES:
            assert set(data) == OPERATION_EDGE_KEYS


# ------------------------------------------------------------------------------------------------ 2. July omission
def test_july_omits_entry_37_using_the_node_january_created(graph):
    assert edges_of(graph, "OMITS_ENTRY") == [(JULY_ITEM_7, ENTRY_37, "OMITS_ENTRY")]
    assert graph.edges[JULY_ITEM_7, ENTRY_37, "OMITS_ENTRY"] == {
        "weight": 1.0, "operation": "OMIT", "document_date": "2023-07-24", "document_year": 2023, "doc_id": JULY_DOC}
    assert not graph.has_edge(JULY_ITEM_7, ENTRY_36, key="OMITS_ENTRY")
    assert entry_nodes(graph) == [ENTRY_36, ENTRY_37]              # the omission did not create a third node
    # Entry 37 keeps its insertion: the graph records history, not the current state.
    assert graph.has_edge(JAN_ITEM_2, ENTRY_37, key="INSERTS_ENTRY")
    assert graph.has_edge(ENTRY_37, SCHEDULE_II, key="PART_OF")


def test_the_omission_alone_creates_the_entry_without_claiming_an_insertion():
    corpus = original_clauses() + july_clauses()                   # January is not in this corpus
    g = build_knowledge_graph(corpus)
    assert entry_nodes(g) == [ENTRY_37]
    assert edges_of(g, *OPERATION_EDGES) == [(JULY_ITEM_7, ENTRY_37, "OMITS_ENTRY")]


# ------------------------------------------------------------------------------------------------ 3. chronology
def test_chronology_comes_from_the_operation_edge_metadata(graph):
    assert history(graph, ENTRY_37) == [("2023-01-30", "INSERT", JAN_ITEM_2), ("2023-07-24", "OMIT", JULY_ITEM_7)]
    assert history(graph, ENTRY_36) == [("2023-01-30", "INSERT", JAN_ITEM_2)]
    dates = [date for date, _, _ in history(graph, ENTRY_37)]
    assert dates == sorted(dates) and dates[0] < dates[1]
    assert [h[1] for h in history(graph, ENTRY_37)] == ["INSERT", "OMIT"]


def test_chronology_does_not_depend_on_the_order_of_the_clauses(corpus, graph):
    reordered = build_knowledge_graph(list(reversed(corpus)))      # July is now parsed before January
    assert history(reordered, ENTRY_37) == history(graph, ENTRY_37)
    assert history(reordered, ENTRY_36) == history(graph, ENTRY_36)


def test_no_current_status_or_effective_date_is_stored_anywhere(graph):
    banned = {"status", "in_force", "omitted", "current", "effective_date", "valid_from", "valid_to", "text"}
    assert not any(banned & set(d) for _, d in graph.nodes(data=True) if d["node_type"] == SCHEDULE_ENTRY)
    assert not any(banned & set(d) for _, _, k, d in graph.edges(keys=True, data=True) if k in OPERATION_EDGES)


# ------------------------------------------------------------------------------------------------ 4. no duplicates
def entry_view(g):
    """Entry nodes with their attributes and every edge that touches an entry, with attributes."""
    nodes = {n: dict(g.nodes[n]) for n in entry_nodes(g)}
    edges = {(u, v, k): dict(d) for u, v, k, d in g.edges(keys=True, data=True) if u in nodes or v in nodes}
    return nodes, edges


def test_reversed_and_rotated_clause_order_gives_the_same_graph(corpus, graph):
    for ordering in (list(reversed(corpus)), corpus[len(corpus) // 2:] + corpus[:len(corpus) // 2]):
        other = build_knowledge_graph(ordering)
        assert sorted(other.nodes) == sorted(graph.nodes)
        assert sorted(other.edges(keys=True)) == sorted(graph.edges(keys=True))
        assert entry_view(other) == entry_view(graph)


def test_repeating_clauses_creates_no_duplicate_nodes_or_edges(corpus, graph):
    doubled = build_knowledge_graph(corpus + corpus)
    assert sorted(doubled.nodes) == sorted(graph.nodes)
    assert sorted(doubled.edges(keys=True)) == sorted(graph.edges(keys=True))
    assert doubled.number_of_edges() == graph.number_of_edges()
    assert entry_view(doubled) == entry_view(graph)
    assert len(entry_nodes(doubled)) == 2


def test_repeated_and_overlapping_operations_in_one_clause_create_each_entry_and_edge_once():
    item = instruction("a::amendment_item_2", [op("INSERT", [36, 37]), op("INSERT", [36, 37]), op("INSERT", [37]),
                                               op("INSERT", [36, 36, 37])])
    g = build_knowledge_graph(original_clauses() + [item])
    assert entry_nodes(g) == [ENTRY_36, ENTRY_37]
    assert len(edges_of(g, "INSERTS_ENTRY")) == 2
    assert sum(1 for n, d in g.nodes(data=True) if d["node_type"] == SCHEDULE_ENTRY) == 2
    assert len([e for e in g.edges(keys=True) if e[2] == "PART_OF" and e[0] in (ENTRY_36, ENTRY_37)]) == 2


# ------------------------------------------------------------------------------------------------ 5. existing relationships
def test_existing_amends_and_schedule_relationships_are_unchanged(graph, baseline):
    for key in ("AMENDS", "INTRODUCES", "INSERTED_AFTER", "REFERS_TO", "MENTIONS"):
        assert edges_of(graph, key) == edges_of(baseline, key), key
    for key in ("AMENDS", "INTRODUCES", "INSERTED_AFTER"):
        assert edges_of(baseline, key), f"the fixture has no {key} edges, so this test would prove nothing"
    assert graph.has_edge(JULY_ITEM_7, SCHEDULE_II, key="AMENDS")         # item 7's own AMENDS edge is kept
    assert not graph.has_edge(JAN_ITEM_2, SCHEDULE_II, key="AMENDS")      # the operations never add AMENDS edges
    old_part_of = set(edges_of(baseline, "PART_OF"))
    assert set(edges_of(graph, "PART_OF")) == old_part_of | {(ENTRY_36, SCHEDULE_II, "PART_OF"),
                                                              (ENTRY_37, SCHEDULE_II, "PART_OF")}
    for key in ("unresolved_amendment_targets", "unresolved_schedule_anchors"):
        assert graph.graph[key] == baseline.graph[key]


def test_schedule_ordering_edges_between_inserted_schedules_are_unchanged(graph, baseline):
    after = edges_of(graph, "INSERTED_AFTER")
    assert after == edges_of(baseline, "INSERTED_AFTER") and len(after) == 3
    assert all(v != ENTRY_36 and v != ENTRY_37 and u not in (ENTRY_36, ENTRY_37) for u, v, _ in after)


# ------------------------------------------------------------------------------------------------ 6. nothing else changes
def test_the_graph_differs_from_the_old_graph_only_by_the_expected_nodes_and_edges(graph, baseline):
    assert set(graph.nodes) - set(baseline.nodes) == {ENTRY_36, ENTRY_37}
    assert set(baseline.nodes) <= set(graph.nodes)
    assert all(graph.nodes[n] == d for n, d in baseline.nodes(data=True))
    new, old = all_edges(graph), all_edges(baseline)
    assert set(new) - set(old) == EXPECTED_NEW_EDGES
    assert set(old) <= set(new) and all(new[e] == d for e, d in old.items())
    assert graph.graph == baseline.graph                                   # the counters are equal here (both 0)
    before, after = graph_stats(baseline), graph_stats(graph)
    assert set(before) == set(after) == {"nodes", "edges", "node_types", "edge_types", "unresolved_amendment_targets"}
    assert after["nodes"] == before["nodes"] + 2 and after["edges"] == before["edges"] + 5
    assert after["node_types"] == {**before["node_types"], "schedule_entry": 2}
    assert after["edge_types"] == {**before["edge_types"], "PART_OF": before["edge_types"]["PART_OF"] + 2,
                                   "INSERTS_ENTRY": 2, "OMITS_ENTRY": 1}


def test_a_corpus_without_any_operations_gets_no_entry_nodes_and_a_zero_counter():
    g = build_knowledge_graph(original_clauses())
    assert entry_nodes(g) == [] and g.graph["unresolved_entry_operations"] == 0
    assert not {k for _, _, k in g.edges(keys=True)} & set(OPERATION_EDGES)


def test_the_new_edge_types_are_not_walked_by_graph_expansion_and_have_no_weights():
    assert not set(OPERATION_EDGES) & STRUCTURAL_EDGE_TYPES
    assert not set(OPERATION_EDGES) & set(EDGE_WEIGHTS)
    assert STRUCTURAL_EDGE_TYPES == set(EDGE_WEIGHTS)                      # the existing consistency rule still holds


@pytest.mark.parametrize("hops", [1, 2, 3])
def test_expansion_on_the_fixture_corpus_is_identical_with_and_without_the_entries(corpus, graph, baseline, hops):
    with_entries = expansions(graph, corpus, hops)
    assert len(with_entries) == len(corpus) and with_entries == expansions(baseline, corpus, hops)


# ------------------------------------------------------------------------------------------------ 7. real corpus
def test_the_real_corpus_gets_exactly_the_two_expected_entry_nodes(real_graph, real_baseline):
    assert entry_nodes(real_graph) == [ENTRY_36, ENTRY_37]
    assert entry_nodes(real_baseline) == []
    assert set(all_edges(real_graph)) - set(all_edges(real_baseline)) == EXPECTED_NEW_EDGES
    assert set(real_graph.nodes) - set(real_baseline.nodes) == {ENTRY_36, ENTRY_37}
    assert real_graph.graph["unresolved_entry_operations"] == 0


@pytest.mark.parametrize("hops", [1, 2, 3])
def test_graph_expansion_from_every_real_clause_is_identical_at_each_hop_limit(real_clauses, real_graph, real_baseline, hops):
    with_entries = expansions(real_graph, real_clauses, hops)
    without_entries = expansions(real_baseline, real_clauses, hops)
    assert len(with_entries) == len(real_clauses) and len(real_clauses) > 0
    changed = [cid for cid in with_entries if with_entries[cid] != without_entries[cid]]
    assert changed == []


def test_the_saved_graph_artifact_structure_is_still_contained_in_a_new_build(real_graph):
    """Everything of the saved artifact that does not depend on the entity extractor is still in the new graph."""
    if not settings.graph_path.is_file():
        pytest.skip(f"{settings.graph_path} not found")
    saved = load_graph(settings.graph_path)
    stable = {"PART_OF", "AMENDS", "INTRODUCES", "INSERTED_AFTER"}
    saved_edges = {e for e in saved.edges(keys=True) if e[2] in stable}
    assert saved_edges <= {e for e in real_graph.edges(keys=True) if e[2] in stable}
    structure = {n: d for n, d in saved.nodes(data=True) if d["node_type"] in ("clause", "rule")}
    assert all(real_graph.nodes[n] == d for n, d in structure.items())


# ------------------------------------------------------------------------------------------------ 8. saving and loading
def test_saving_and_loading_preserves_the_entry_nodes_and_edges(graph, tmp_path):
    save_graph(graph, tmp_path / "graph.json")
    loaded = load_graph(tmp_path / "graph.json")
    assert sorted(loaded.nodes) == sorted(graph.nodes) and entry_nodes(loaded) == [ENTRY_36, ENTRY_37]
    assert all(loaded.nodes[n] == d for n, d in graph.nodes(data=True))
    assert all_edges(loaded) == all_edges(graph)
    assert loaded.graph == graph.graph and loaded.graph["unresolved_entry_operations"] == 0
    assert isinstance(loaded.nodes[ENTRY_37]["entry_number"], int)
    assert loaded.edges[JULY_ITEM_7, ENTRY_37, "OMITS_ENTRY"]["document_date"] == "2023-07-24"
    assert history(loaded, ENTRY_37) == history(graph, ENTRY_37)
    save_graph(loaded, tmp_path / "again.json")                            # a second round trip changes nothing
    assert json.loads((tmp_path / "again.json").read_text("utf-8")) == json.loads((tmp_path / "graph.json").read_text("utf-8"))


# ------------------------------------------------------------------------------------------------ 9. old graph files
def test_an_old_graph_file_without_entry_nodes_or_the_new_counter_still_loads(baseline, tmp_path):
    save_graph(baseline, tmp_path / "old.json")
    payload = json.loads((tmp_path / "old.json").read_text("utf-8"))
    payload["meta"].pop("unresolved_entry_operations")                     # files written before the counter existed
    (tmp_path / "old.json").write_text(json.dumps(payload), encoding="utf-8")
    old = load_graph(tmp_path / "old.json")
    assert entry_nodes(old) == [] and "unresolved_entry_operations" not in old.graph
    stats = graph_stats(old)
    assert "schedule_entry" not in stats["node_types"] and "INSERTS_ENTRY" not in stats["edge_types"]
    seeds = [d["clause_id"] for _, d in old.nodes(data=True) if d["node_type"] == "clause"]
    assert expansions(old, [Clause.from_dict({"clause_id": cid, "doc_id": "d", "document_name": "n", "document_date": None,
                                              "document_year": None, "is_amendment": False, "clause_ref": "r", "text": "t",
                                              "page_start": 1, "page_end": 1}) for cid in seeds], 2)   # expansion runs on it


def test_a_minimal_old_format_graph_file_loads(tmp_path):
    payload = {"meta": {"unresolved_amendment_targets": 0, "unresolved_schedule_anchors": 0},
               "nodes": [{"id": "clause:a", "node_type": "clause", "label": "Rule 1", "clause_id": "a"},
                         {"id": "rule:d:1", "node_type": "rule", "label": "d: 1", "rule_number": "1", "doc_id": "d"}],
               "edges": [{"source": "clause:a", "target": "rule:d:1", "key": "PART_OF", "weight": 1.0}]}
    (tmp_path / "g.json").write_text(json.dumps(payload), encoding="utf-8")
    g = load_graph(tmp_path / "g.json")
    assert g.number_of_nodes() == 2 and entry_nodes(g) == [] and graph_stats(g)["edges"] == 1


def test_the_graph_artifact_on_disk_loads_whatever_it_contains():
    if not settings.graph_path.is_file():
        pytest.skip(f"{settings.graph_path} not found")
    on_disk = load_graph(settings.graph_path)
    stats = graph_stats(on_disk)
    assert stats["nodes"] == on_disk.number_of_nodes() and stats["edges"] == on_disk.number_of_edges()
    assert set(stats["node_types"]) <= {"clause", "rule", "entity", "schedule_entry"}


# ------------------------------------------------------------------------------------------------ 10. unresolved targets
def build(*clauses, originals=None):
    return build_knowledge_graph((originals if originals is not None else original_clauses()) + list(clauses))


def test_a_schedule_that_does_not_exist_is_counted_and_creates_nothing():
    g = build(instruction("a::amendment_item_2", [op("INSERT", [3, 4], schedule="Schedule IX")]))
    assert entry_nodes(g) == [] and g.graph["unresolved_entry_operations"] == 1
    assert not {k for _, _, k in g.edges(keys=True)} & set(OPERATION_EDGES)


def test_a_rule_number_is_never_mistaken_for_a_schedule():
    g = build(instruction("a::amendment_item_2", [op("OMIT", [1], schedule="5")]))
    assert entry_nodes(g) == [] and g.graph["unresolved_entry_operations"] == 1


def test_the_schedule_must_belong_to_a_document_the_amendment_names():
    g = build(instruction("a::amendment_item_2", [op("INSERT", [36])], amends=("some_other_document",)))
    assert entry_nodes(g) == [] and g.graph["unresolved_entry_operations"] == 1


def test_without_a_named_document_a_name_shared_by_two_schedules_is_not_guessed():
    other = original_clauses("other_rules_2020", "Other Rules, 2020")
    g = build(instruction("a::amendment_item_2", [op("INSERT", [36])], amends=()), originals=original_clauses() + other)
    assert entry_nodes(g) == [] and g.graph["unresolved_entry_operations"] == 1


def test_without_a_named_document_a_unique_schedule_name_resolves():
    g = build(instruction("a::amendment_item_2", [op("INSERT", [36])], amends=()))
    assert entry_nodes(g) == [ENTRY_36] and g.graph["unresolved_entry_operations"] == 0


def test_the_named_document_decides_which_of_two_identical_schedule_names_is_used():
    other_id = "other_rules_2020"
    originals = original_clauses() + original_clauses(other_id, "Other Rules, 2020")
    g = build(instruction("a::amendment_item_2", [op("INSERT", [36])], amends=(other_id,)), originals=originals)
    assert entry_nodes(g) == [schedule_entry_node(other_id, "Schedule II", 36)]
    assert g.has_edge(schedule_entry_node(other_id, "Schedule II", 36), rule_node(other_id, "Schedule II"), key="PART_OF")
    both = build(instruction("a::amendment_item_2", [op("INSERT", [36])], amends=(ORIGINAL_DOC, other_id)),
                 originals=originals)
    assert entry_nodes(both) == sorted([ENTRY_36, schedule_entry_node(other_id, "Schedule II", 36)])


def test_resolved_and_unresolved_operations_in_one_clause_are_handled_separately():
    item = instruction("a::amendment_item_2", [op("INSERT", [36]), op("OMIT", [3], schedule="Schedule IX"), op("OMIT", [37])])
    g = build(item, instruction("b::amendment_item_3", [op("INSERT", [8], schedule="Schedule VIII")], doc_id="amendment_y"))
    assert entry_nodes(g) == [ENTRY_36, ENTRY_37] and g.graph["unresolved_entry_operations"] == 2


def test_operations_that_are_not_schedule_entry_inserts_or_omits_are_ignored_not_counted():
    item = instruction("a::amendment_item_2", [op("SUBSTITUTE", [36]), op("INSERT", [36], target_type="rule"),
                                               op("INSERT", [], schedule="Schedule II")])
    g = build(item)
    assert entry_nodes(g) == [] and g.graph["unresolved_entry_operations"] == 0


# ------------------------------------------------------------------------------------------------ the graph visualiser
def visualizer():
    """The visualiser module, or a skip when it cannot be imported here (it needs the pyvis package)."""
    try:
        from src.knowledge_graph import graph_visualizer
    except ImportError as exc:
        pytest.skip(f"graph visualiser not importable: {exc}")
    return graph_visualizer


class RecordingNetwork:
    """Replaces pyvis.Network so a test can see which shape, colour, label and title were chosen."""

    instances = []

    def __init__(self, **kwargs):
        self.nodes, self.edges = {}, []
        RecordingNetwork.instances.append(self)

    def add_node(self, node_id, **kwargs):
        self.nodes[node_id] = kwargs

    def add_edge(self, source, target, **kwargs):
        self.edges.append({"from": source, "to": target, **kwargs})

    def barnes_hut(self, **kwargs):
        pass

    def generate_html(self, notebook=False):
        return "<html></html>"


def rendered(viz, monkeypatch, view_graph, highlight=None):
    """(nodes by id, edges) that render_pyvis_html passes to the network drawing library."""
    RecordingNetwork.instances = []
    monkeypatch.setattr(viz, "Network", RecordingNetwork)
    viz.render_pyvis_html(view_graph, highlight_clause_ids=highlight)
    network = RecordingNetwork.instances[-1]
    return network.nodes, network.edges


def view_entry_edges(view):
    return sorted((u, v, k) for u, v, k in view.edges(keys=True) if k in OPERATION_EDGES + ("PART_OF",))


def test_the_entities_and_rules_view_shows_the_entry_nodes_and_their_three_relationships(graph, baseline):
    viz = visualizer()
    view, old_view = viz.build_view_graph(graph, "entities+rules"), viz.build_view_graph(baseline, "entities+rules")
    assert sorted(n for n, d in view.nodes(data=True) if d["node_type"] == SCHEDULE_ENTRY) == [ENTRY_36, ENTRY_37]
    assert view.nodes[ENTRY_37] == graph.nodes[ENTRY_37]                       # the node's attributes are carried over
    assert view_entry_edges(view) == sorted(EXPECTED_NEW_EDGES)               # PART_OF x2, INSERTS_ENTRY x2, OMITS_ENTRY x1
    assert view.edges[JAN_ITEM_2, ENTRY_37, "INSERTS_ENTRY"] == {
        "count": 1, "operation": "INSERT", "document_date": "2023-01-30", "document_year": 2023, "doc_id": JAN_DOC}
    assert view.edges[JULY_ITEM_7, ENTRY_37, "OMITS_ENTRY"] == {
        "count": 1, "operation": "OMIT", "document_date": "2023-07-24", "document_year": 2023, "doc_id": JULY_DOC}
    assert view.edges[ENTRY_36, SCHEDULE_II, "PART_OF"] == {"count": 1}
    for node in (JAN_ITEM_2, JULY_ITEM_7, SCHEDULE_II):                        # the ends of those edges are drawn too
        assert node in view


def test_the_entities_and_rules_view_keeps_everything_it_showed_before(graph, baseline):
    viz = visualizer()
    view, old_view = viz.build_view_graph(graph, "entities+rules"), viz.build_view_graph(baseline, "entities+rules")
    new_edges = {(u, v, k): d for u, v, k, d in view.edges(keys=True, data=True)}
    old_edges = {(u, v, k): d for u, v, k, d in old_view.edges(keys=True, data=True)}
    assert old_edges and set(old_edges) <= set(new_edges) and all(new_edges[e] == d for e, d in old_edges.items())
    assert set(new_edges) - set(old_edges) == EXPECTED_NEW_EDGES
    assert set(old_view.nodes) <= set(view.nodes) and all(view.nodes[n] == d for n, d in old_view.nodes(data=True))
    endpoints = {n for u, v, _ in EXPECTED_NEW_EDGES for n in (u, v)}
    assert set(view.nodes) - set(old_view.nodes) <= endpoints                  # only the entries and their relations
    assert not [e for e in old_edges if e[2] in OPERATION_EDGES]               # a graph without entries shows none


def test_the_other_views_are_not_changed_by_entry_nodes_and_unknown_views_still_fail(graph, baseline):
    viz = visualizer()
    with_entries, without = viz.build_view_graph(graph, "entities"), viz.build_view_graph(baseline, "entities")
    assert sorted(with_entries.nodes(data=True)) == sorted(without.nodes(data=True))
    assert sorted(with_entries.edges(keys=True)) == sorted(without.edges(keys=True))
    with pytest.raises(ValueError):
        viz.build_view_graph(graph, "everything")


def test_a_graph_without_entry_nodes_gets_no_entry_nodes_in_any_view(baseline, monkeypatch):
    viz = visualizer()
    for name in viz.VIEWS:
        highlight = [JAN_ITEM_2[len("clause:"):]]
        view = viz.build_view_graph(baseline, name, highlight_clause_ids=highlight)
        nodes, edges = rendered(viz, monkeypatch, view, highlight)
        assert not any(d["node_type"] == SCHEDULE_ENTRY for _, d in view.nodes(data=True))
        assert not any(n["shape"] == "diamond" for n in nodes.values())
        assert not any(e["label"] in ("inserts entry", "omits entry") for e in edges)


def test_the_evidence_view_of_an_instruction_includes_the_entries_it_inserted_or_omitted(graph):
    viz = visualizer()
    january = viz.build_view_graph(graph, "evidence", highlight_clause_ids=[JAN_ITEM_2[len("clause:"):]])
    assert {n for n in january if n.startswith("entry:")} == {ENTRY_36, ENTRY_37}
    assert view_entry_edges(january) == [(JAN_ITEM_2, ENTRY_36, "INSERTS_ENTRY"), (JAN_ITEM_2, ENTRY_37, "INSERTS_ENTRY")]
    july = viz.build_view_graph(graph, "evidence", highlight_clause_ids=[JULY_ITEM_7[len("clause:"):]])
    assert {n for n in july if n.startswith("entry:")} == {ENTRY_37}
    # Item 7 also AMENDS Schedule II, so Schedule II is in its neighbourhood and the entry's PART_OF link is drawn too.
    assert SCHEDULE_II in july
    assert view_entry_edges(july) == sorted([(JULY_ITEM_7, ENTRY_37, "OMITS_ENTRY"), (ENTRY_37, SCHEDULE_II, "PART_OF")])


def test_entry_nodes_are_drawn_as_teal_diamonds_with_a_short_label(graph, monkeypatch):
    viz = visualizer()
    nodes, _ = rendered(viz, monkeypatch, viz.build_view_graph(graph, "entities+rules"))
    entry = nodes[ENTRY_37]
    assert entry["shape"] == "diamond" and entry["color"] == viz._ENTRY_COLOR == "#17A2B8"
    assert entry["label"] == "Schedule II S.No. 37"                      # not the long "<document>: ..." label
    assert entry["title"] == f"Schedule entry: Schedule II S.No. 37 ({ORIGINAL_NAME})"
    assert nodes[ENTRY_36]["label"] == "Schedule II S.No. 36" and entry["size"] > 14
    others = {(n["shape"], n["color"]) for node, n in nodes.items() if not node.startswith("entry:")}
    assert ("diamond", viz._ENTRY_COLOR) not in others                   # no other node type looks like an entry
    assert not any(shape == "diamond" or color == viz._ENTRY_COLOR for shape, color in others)


def test_entry_relationships_are_labelled_and_say_what_was_done_and_when(graph, monkeypatch):
    viz = visualizer()
    _, edges = rendered(viz, monkeypatch, viz.build_view_graph(graph, "entities+rules"))
    by_pair = {(e["from"], e["to"], e["label"]): e["title"] for e in edges}
    assert by_pair[(JAN_ITEM_2, ENTRY_37, "inserts entry")] == "INSERTS_ENTRY (x1) - INSERT, 2023-01-30"
    assert by_pair[(JULY_ITEM_7, ENTRY_37, "omits entry")] == "OMITS_ENTRY (x1) - OMIT, 2023-07-24"
    assert by_pair[(ENTRY_36, SCHEDULE_II, "part of")] == "PART_OF (x1)"
    assert all(e["arrows"] == "to" for e in edges)


def test_existing_node_and_edge_styles_and_the_highlighting_still_work(graph, monkeypatch):
    viz = visualizer()
    highlight = [JAN_ITEM_2[len("clause:"):]]
    view = viz.build_view_graph(graph, "entities+rules", highlight_clause_ids=highlight)
    nodes, edges = rendered(viz, monkeypatch, view, highlight)
    assert nodes[JAN_ITEM_2]["color"] == viz._HIGHLIGHT_COLOR and nodes[JAN_ITEM_2]["title"].endswith("(retrieved evidence)")
    assert nodes[JAN_ITEM_2]["shape"] == "triangle"
    assert nodes[JULY_ITEM_7]["shape"] == "triangle" and nodes[JULY_ITEM_7]["color"] == viz._AMENDMENT_COLOR
    assert nodes[SCHEDULE_II]["shape"] == "square" and nodes[SCHEDULE_II]["color"] == viz._RULE_COLOR
    assert nodes[ENTRY_37]["color"] != viz._HIGHLIGHT_COLOR                  # only the retrieved clause is highlighted
    assert any(n["shape"] == "dot" for n in nodes.values())                  # entities are still drawn
    amends = [e for e in edges if e["label"] == "amends"]
    assert amends and all(e["title"].startswith("AMENDS (x") and e["title"].endswith(")") and " - " not in e["title"]
                          for e in amends)                                            # existing tooltips keep their format


def test_entry_nodes_with_missing_attributes_do_not_break_the_drawing(monkeypatch):
    viz = visualizer()
    sparse = nx.MultiDiGraph()
    sparse.add_node("entry:d:Schedule II:5", node_type=SCHEDULE_ENTRY)                       # nothing but the type
    sparse.add_node("entry:d:Schedule II:6", node_type=SCHEDULE_ENTRY, label=None, schedule=None, entry_number=None,
                    document_name=None)
    sparse.add_node("entry:d:Schedule II:7", node_type=SCHEDULE_ENTRY, label="D: Schedule II S.No. 7", schedule="Schedule II")
    sparse.add_node("clause:c", node_type="clause", label="Amendment item 2", document_name="D", is_amendment=True)
    sparse.add_edge("clause:c", "entry:d:Schedule II:5", key="INSERTS_ENTRY", count=1)       # no operation or date
    nodes, edges = rendered(viz, monkeypatch, sparse)
    assert nodes["entry:d:Schedule II:5"]["label"] == "entry:d:Schedule II:5"                 # falls back to the node id
    assert nodes["entry:d:Schedule II:5"]["title"].startswith("Schedule entry: ")
    assert nodes["entry:d:Schedule II:6"]["label"] == "entry:d:Schedule II:6"
    assert nodes["entry:d:Schedule II:7"]["label"] == "D: Schedule II S.No. 7"                # no number: the stored label
    assert all(n["shape"] == "diamond" for node, n in nodes.items() if node.startswith("entry:"))
    assert edges == [{"from": "clause:c", "to": "entry:d:Schedule II:5", "label": "inserts entry",
                      "title": "INSERTS_ENTRY (x1)", "width": 1.5, "arrows": "to"}]


def test_pruning_to_a_small_number_of_nodes_still_works_with_entry_nodes(graph, monkeypatch):
    viz = visualizer()
    for limit in (1, 5, 12):
        view = viz.build_view_graph(graph, "entities+rules", max_nodes=limit)
        assert view.number_of_nodes() <= limit
        rendered(viz, monkeypatch, view)                                                      # still draws without error


def test_the_html_is_produced_for_a_view_with_entries(graph):
    viz = visualizer()
    html = viz.render_pyvis_html(viz.build_view_graph(graph, "entities+rules"))
    assert isinstance(html, str) and "diamond" in html and "Schedule II S.No. 37" in html


def test_on_the_real_corpus_no_entry_is_pruned_from_the_default_view(real_graph, real_baseline):
    viz = visualizer()
    view = viz.build_view_graph(real_graph, "entities+rules")                  # the default limit is 150 nodes
    assert sorted(n for n in view if n.startswith("entry:")) == [ENTRY_36, ENTRY_37]
    assert view_entry_edges(view) == sorted(EXPECTED_NEW_EDGES)
    old = viz.build_view_graph(real_baseline, "entities+rules")
    assert old.number_of_nodes() < 150 and view.number_of_nodes() < 150
    assert set(old.nodes) <= set(view.nodes) and set(old.edges(keys=True)) <= set(view.edges(keys=True))
