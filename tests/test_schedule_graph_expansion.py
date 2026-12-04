"""Graph expansion over INTRODUCES and INSERTED_AFTER (schedules inserted by an amendment).

Uses the real graph built from the extracted July 2023 notification (tests/real_july2023_amendment.py):
item 8 inserts Schedule II-A, II-B and II-C after the original Schedule II.

Hop arithmetic (weights in graph_expansion.EDGE_WEIGHTS; a path scores the product of its weights):
  item 8 --INTRODUCES .9--> schedule --PART_OF .8--> its clauses                 = 0.72  (2 hops)
  clause --PART_OF .8--> schedule --INSERTED_AFTER .6--> schedule --PART_OF .8--> clauses = 0.384 (3 hops)
"""
import importlib
from pathlib import Path

import pytest

from config.settings import settings
from src.ingestion.clause_parser import parse_document
from src.ingestion.pdf_extractor import PageText, build_document_info
from src.ingestion.text_cleaner import clean_pages
from src.knowledge_graph import graph_builder, graph_expansion
from src.knowledge_graph.graph_builder import STRUCTURAL_EDGE_TYPES, build_knowledge_graph, clause_node
from src.knowledge_graph.graph_expansion import EDGE_WEIGHTS, _neighbors, expand_from_seeds
from src.schemas import DocumentInfo
from tests.conftest import AMENDMENT_DOC_ID, ORIGINAL_DOC_ID
from tests.real_july2023_amendment import PAGES

JULY = "ewaste_amendment_2023_jul"
ITEM_8 = f"{JULY}::amendment_item_8"
ITEM_7 = f"{JULY}::amendment_item_7"
ORIGINAL_SCHEDULE_II = "ewaste_rules_2022::schedule_ii"


@pytest.fixture(scope="module")
def july():
    cleaned = clean_pages([PageText(n, text) for n, text in PAGES])
    meta = build_document_info(Path("ewaste_amendment_2023_jul.pdf"), cleaned, {"amends_document_ids": ["ewaste_rules_2022"]})
    amendment = parse_document(meta, cleaned)
    original = parse_document(
        DocumentInfo(doc_id="ewaste_rules_2022", document_name="E-Waste (Management) Rules, 2022", file_name="o.pdf", document_year=2022),
        [PageText(1, "1. Short title. - (1) These rules apply.\n5. Duties of maker. - (1) A maker shall act.\nSCHEDULE - II\nItem A\nItem B")])
    graph = build_knowledge_graph(original + amendment)
    schedule_of = {c.clause_id: c.schedule for c in amendment if c.schedule}
    return graph, schedule_of


def expand(graph, seed, hops, **kwargs):
    kwargs.setdefault("max_candidates", 100)
    return {c.clause_id: c for c in expand_from_seeds(graph, {seed: 1.0}, max_hops=hops, **kwargs)}


# ---------------------------------------------------------------- weights are complete and consistent
def test_every_structural_edge_type_has_a_weight():
    assert STRUCTURAL_EDGE_TYPES == set(EDGE_WEIGHTS)
    assert {"INTRODUCES", "INSERTED_AFTER"} <= STRUCTURAL_EDGE_TYPES
    assert all(0 < weight <= 1 for weight in EDGE_WEIGHTS.values())


def test_neighbors_never_yields_an_edge_type_without_a_weight(july):
    graph, _ = july
    seen = {key for node in graph.nodes for _, key in _neighbors(graph, node)}
    assert seen <= set(EDGE_WEIGHTS)
    assert {"INTRODUCES", "INSERTED_AFTER", "PART_OF", "AMENDS"} <= seen          # the real graph really has them


def test_an_unweighted_structural_edge_type_fails_loudly_at_import(monkeypatch):
    monkeypatch.setattr(graph_builder, "STRUCTURAL_EDGE_TYPES", STRUCTURAL_EDGE_TYPES | {"INVENTED_TYPE"})
    try:
        with pytest.raises(RuntimeError, match="INVENTED_TYPE"):
            importlib.reload(graph_expansion)
    finally:
        monkeypatch.undo()
        importlib.reload(graph_expansion)                                          # restore the real module
    assert set(graph_expansion.EDGE_WEIGHTS) == STRUCTURAL_EDGE_TYPES


def test_weights_of_the_four_original_edge_types_are_unchanged_and_new_ones_sit_between_them():
    assert {k: EDGE_WEIGHTS[k] for k in ("AMENDS", "REFERS_TO", "PART_OF", "MENTIONS")} == \
        {"AMENDS": 1.0, "REFERS_TO": 0.9, "PART_OF": 0.8, "MENTIONS": 0.8}
    assert EDGE_WEIGHTS["INTRODUCES"] == 0.9 and EDGE_WEIGHTS["INSERTED_AFTER"] == 0.6
    assert EDGE_WEIGHTS["AMENDS"] >= EDGE_WEIGHTS["INTRODUCES"] > EDGE_WEIGHTS["PART_OF"] > EDGE_WEIGHTS["INSERTED_AFTER"]


def test_default_hop_limit_is_still_two():
    assert settings.graph_max_hops == 2


# ---------------------------------------------------------------- INTRODUCES + PART_OF (2 hops)
def test_item_8_reaches_every_clause_of_schedules_ii_a_ii_b_and_ii_c_in_two_hops(july):
    graph, schedule_of = july
    found = expand(graph, ITEM_8, settings.graph_max_hops)
    assert set(found) == set(schedule_of)                                           # all 9 schedule chunks, nothing else
    assert {schedule_of[cid] for cid in found} == {"Schedule II-A", "Schedule II-B", "Schedule II-C"}
    assert {s: sum(v == s for v in schedule_of.values()) for s in set(schedule_of.values())} == \
        {"Schedule II-A": 2, "Schedule II-B": 2, "Schedule II-C": 5}
    for candidate in found.values():
        assert candidate.score == pytest.approx(EDGE_WEIGHTS["INTRODUCES"] * EDGE_WEIGHTS["PART_OF"])      # 0.72
        assert candidate.reasons == ["connected to Amendment item 8"]


def test_the_expansion_from_item_8_has_no_duplicates_and_excludes_the_seed(july):
    graph, _ = july
    result = expand_from_seeds(graph, {ITEM_8: 1.0}, max_hops=2, max_candidates=100)
    ids = [c.clause_id for c in result]
    assert len(ids) == len(set(ids)) and ITEM_8 not in ids
    assert [c.score for c in result] == sorted((c.score for c in result), reverse=True)


def test_a_schedule_clause_reaches_its_siblings_and_the_instruction_that_inserted_it(july):
    graph, schedule_of = july
    seed = next(cid for cid, label in schedule_of.items() if label == "Schedule II-C")
    found = expand(graph, seed, 2)
    siblings = {cid for cid, label in schedule_of.items() if label == "Schedule II-C"} - {seed}
    assert siblings <= set(found) and found[ITEM_8].score == pytest.approx(0.8 * 0.9)         # PART_OF then INTRODUCES
    assert all(found[cid].score == pytest.approx(0.8 * 0.8) for cid in siblings)               # sibling via the schedule node
    assert not any(schedule_of.get(cid) == "Schedule II-B" for cid in found)                    # II-B is 3 hops away


# ---------------------------------------------------------------- INSERTED_AFTER
def test_inserted_after_is_walked_without_a_key_error_even_at_two_hops(july):
    graph, schedule_of = july
    # From item 8 the second hop already crosses INSERTED_AFTER edges (II-A -> original Schedule II, II-B -> II-A, ...).
    hit = [(u, v) for u, v, k in graph.edges(keys=True) if k == "INSERTED_AFTER"]
    assert len(hit) == 3
    assert expand(graph, ITEM_8, 2) and expand(graph, ITEM_8, 3)


def test_inserted_after_links_neighbouring_schedules_with_three_hops(july):
    graph, schedule_of = july
    seed = next(cid for cid, label in schedule_of.items() if label == "Schedule II-C")
    assert not any(schedule_of.get(cid) == "Schedule II-B" for cid in expand(graph, seed, 2))
    three = expand(graph, seed, 3)
    ii_b = {cid for cid, label in schedule_of.items() if label == "Schedule II-B"}
    assert ii_b <= set(three)
    for cid in ii_b:                                                                 # PART_OF x INSERTED_AFTER x PART_OF
        assert three[cid].score == pytest.approx(EDGE_WEIGHTS["PART_OF"] * EDGE_WEIGHTS["INSERTED_AFTER"] * EDGE_WEIGHTS["PART_OF"])
    assert not any(schedule_of.get(cid) == "Schedule II-A" for cid in three)         # II-A is 5 hops from II-C


# ------------------------------- the stated limitation: original Schedule II does not reach the inserted schedules
def test_two_hops_from_the_original_schedule_ii_do_not_reach_inserted_schedule_clauses(july):
    graph, schedule_of = july
    two = expand(graph, ORIGINAL_SCHEDULE_II, 2)
    assert not (set(two) & set(schedule_of))                                          # no inserted-schedule clause at 2 hops
    assert set(two) == {ITEM_7}                                                       # only the AMENDS link of item 7
    assert two[ITEM_7].score == pytest.approx(EDGE_WEIGHTS["AMENDS"] * EDGE_WEIGHTS["PART_OF"])


def test_three_hops_from_the_original_schedule_ii_reach_ii_a_only(july):
    graph, schedule_of = july
    three = expand(graph, ORIGINAL_SCHEDULE_II, 3)
    reached = {schedule_of[cid] for cid in three if cid in schedule_of}
    assert reached == {"Schedule II-A"}                                               # II-B and II-C need 4 and 5 hops
    assert three[ITEM_8].score == pytest.approx(0.8 * 0.6 * 0.9)                      # PART_OF, INSERTED_AFTER, INTRODUCES
    assert all(three[cid].score == pytest.approx(0.8 * 0.6 * 0.8) for cid in three if schedule_of.get(cid) == "Schedule II-A")


# ---------------------------------------------------------------- general invariants
@pytest.mark.parametrize("hops", [1, 2, 3])
def test_no_duplicates_seeds_excluded_and_limits_respected_for_every_seed(july, hops):
    graph, schedule_of = july
    seeds = [ITEM_8, ITEM_7, ORIGINAL_SCHEDULE_II] + list(schedule_of)
    for seed in seeds:
        full = expand_from_seeds(graph, {seed: 1.0}, max_hops=hops, max_candidates=100)
        ids = [c.clause_id for c in full]
        assert len(ids) == len(set(ids)) and seed not in ids
        limited = expand_from_seeds(graph, {seed: 1.0}, max_hops=hops, max_candidates=3)
        assert [c.clause_id for c in limited] == ids[:3]                              # the limit keeps the top scorers


def test_multiple_seeds_accumulate_instead_of_duplicating(july):
    graph, schedule_of = july
    seeds = {cid: 1.0 for cid, label in schedule_of.items() if label == "Schedule II-C"}
    result = expand_from_seeds(graph, seeds, max_hops=2, max_candidates=100)
    ids = [c.clause_id for c in result]
    assert len(ids) == len(set(ids)) and not (set(ids) & set(seeds))
    assert next(c for c in result if c.clause_id == ITEM_8).score == pytest.approx(5 * 0.8 * 0.9)   # five seeds, one bridge


# ---------------------------------------------------------------- the four original edge types behave as before
@pytest.fixture()
def fixture_graph(clauses):
    return build_knowledge_graph(clauses), {c.clause_id: c.clause_ref for c in clauses}, \
        {(c.doc_id, c.clause_ref): c.clause_id for c in clauses}


def scores(graph, names, seed, **kwargs):
    result = expand_from_seeds(graph, {seed: 1.0}, max_candidates=50, **kwargs)
    return {names[c.clause_id]: round(c.score, 4) for c in result}


def test_original_edge_types_give_exactly_the_same_scores_as_before(fixture_graph):
    graph, names, ids = fixture_graph
    # PART_OF (siblings), AMENDS, MENTIONS (shared specific entities) combined, exactly as before this change.
    assert scores(graph, names, ids[(ORIGINAL_DOC_ID, "Rule 3(1)")], max_hops=2) == {
        "Rule 3(2)": 1.5787, "Rule 5": 1.1893, "Amendment item 2": 0.8,
        "Rule 2(1)(b)": 0.4693, "Rule 2(1)(a)": 0.4693, "Rule 4": 0.4693}
    # REFERS_TO ("subject to rule 4") then AMENDS: Rule 3(2) -> rule 4 -> Amendment item 3 = 0.9 x 1.0
    assert scores(graph, names, ids[(ORIGINAL_DOC_ID, "Rule 3(2)")], max_hops=2) == {
        "Rule 5": 1.9993, "Rule 3(1)": 1.5787, "Rule 4": 1.1893, "Amendment item 3": 0.9, "Amendment item 2": 0.8,
        "Rule 2(1)(b)": 0.4693, "Rule 2(1)(a)": 0.4693}
    assert scores(graph, names, ids[(AMENDMENT_DOC_ID, "Amendment item 2")], max_hops=2) == {
        "Rule 5": 0.9, "Rule 3(1)": 0.8, "Rule 3(2)": 0.8}


def test_query_entity_seeds_still_work(fixture_graph):
    graph, names, _ = fixture_graph
    result = expand_from_seeds(graph, {}, query_entities=["EPR Certificate"], max_hops=1, hub_fraction=1.0, max_candidates=50)
    assert {names[c.clause_id]: round(c.score, 4) for c in result} == {"Rule 3(1)": 0.3733}


def test_graphs_without_inserted_schedules_have_no_new_edge_types(fixture_graph):
    graph, _, _ = fixture_graph
    assert not {k for _, _, k in graph.edges(keys=True)} & {"INTRODUCES", "INSERTED_AFTER"}