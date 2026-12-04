"""Structured metadata for amendments that insert / omit individual entries of an existing schedule.

Two real instructions are covered (and ONLY these two wordings are claimed to be supported):

* G.S.R. 61(E), 30 Jan 2023, item 2:   (i) rule 16(5) wording is substituted;
                                       (ii) in Schedule - II, after Sl. No. 35 ... entries 36 and 37 are inserted.
* G.S.R. 534(E), 24 Jul 2023, item 7:  in Schedule-II, S.No. 37 and the entries relating thereto are omitted.

The January text below is item 2 exactly as it is stored in data/processed/clauses.json (the July text comes from
the existing real fixture tests/real_july2023_amendment.py).
"""
import csv
import dataclasses
import json
import textwrap
from pathlib import Path

import pytest

from src.ingestion.clause_parser import find_schedule_entry_operations, parse_document
from src.ingestion.pdf_extractor import PageText, build_document_info
from src.ingestion.text_cleaner import clean_pages
from src.knowledge_graph.graph_builder import build_knowledge_graph
from src.pipeline import IngestionReport, load_clauses, save_processed, write_review_csv
from src.schemas import AmendmentOperation, Clause, DocumentInfo
from tests.real_july2023_amendment import PAGES as JULY_PAGES

JAN_DOC = "ewaste_amendment_2023_jan"
JAN_PREAMBLE = (
    "MINISTRY OF ENVIRONMENT, FOREST AND CLIMATE CHANGE NOTIFICATION New Delhi, the 30th January, 2023 G.S.R. 61(E).—"
    "In exercise of powers conferred by sections 6, 8 and 25 of the Environment (Protection) Act, 1986 (29 of 1986) "
    "read with sub-rule (3) of rule 5 of the Environment (Protection) Rules, 1986, the Central Government hereby "
    "makes the following rules to amend the E-Waste (Management) Rules, 2022, namely: -")
JAN_ITEM_1 = ("1. Short title and commencement. - (1) These rules may be called E-Waste (Management) Amendment Rules, "
              "2023. (2) They shall come into force from the 1st day of April, 2023.")
JAN_ITEM_2 = (
    "2. In the E-Waste (Management) Rules, 2022, - (i) in rule 16, in sub-rule (5), for the words ‘‘in the product "
    "user documentation’’, the words ‘‘as and when required by the Central Pollution Control Board’’ shall be "
    "substituted; (ii) in Schedule - II, after Sl. No. 35 and entries relating thereto, the following Sl. Nos. and "
    "entries shall be inserted, namely: - ‘‘36. Cadmium and lead in Solar panels/cells, solar Photovoltaic "
    "panels/cells/modules as listed in Schedule - I 37. Lead in Medical Devices (with the exception of all implanted "
    "and infected products) as listed in Schedule - I.’’.")
JULY_ITEM_7 = "7. In Schedule-II to the said rules, in the Table, S.No. 37 and the entries relating thereto shall be omitted."

INSERT_36_37 = AmendmentOperation("INSERT", "schedule_entry", "Schedule II", [36, 37])
OMIT_37 = AmendmentOperation("OMIT", "schedule_entry", "Schedule II", [37])


def _wrap(text, width):
    return textwrap.wrap(text, width=width, break_long_words=False, break_on_hyphens=False)


def jan_info():
    return DocumentInfo(doc_id=JAN_DOC, document_name="E-Waste (Management) Amendment Rules, 2023",
                        file_name=f"{JAN_DOC}.pdf", document_date="2023-01-30", document_year=2023,
                        is_amendment=True, amends_document_ids=["ewaste_rules_2022"])


def jan_clauses(width=90, max_chars=1200):
    lines = _wrap(JAN_PREAMBLE, width) + _wrap(JAN_ITEM_1, width) + _wrap(JAN_ITEM_2, width)
    return parse_document(jan_info(), [PageText(2, "\n".join(lines))], max_chars)


def by_ref(clauses):
    return {c.clause_ref: c for c in clauses}


@pytest.fixture()
def jan():
    return jan_clauses()


@pytest.fixture(scope="module")
def july():
    cleaned = clean_pages([PageText(n, text) for n, text in JULY_PAGES])
    meta = build_document_info(Path("ewaste_amendment_2023_jul.pdf"), cleaned,
                               {"amends_document_ids": ["ewaste_rules_2022"]})
    return parse_document(meta, cleaned)


# ---------------------------------------------------------------- January 2023, item 2
def test_january_item_2_inserts_entries_36_and_37_into_schedule_ii(jan):
    item2 = by_ref(jan)["Amendment item 2"]
    assert item2.amendment_operations == [INSERT_36_37]
    operation = item2.amendment_operations[0]
    assert (operation.operation, operation.target_type, operation.schedule, operation.entries) == \
        ("INSERT", "schedule_entry", "Schedule II", [36, 37])


def test_january_item_2_keeps_every_existing_field(jan):
    item2 = by_ref(jan)["Amendment item 2"]
    assert item2.amends_rules == ["16"]                      # the Schedule II change is NOT added to amends_rules
    assert item2.amends_document_ids == ["ewaste_rules_2022"]
    assert item2.introduces_schedules == []
    assert item2.schedule is None and item2.amendment_item is None and item2.insert_after_schedule is None
    assert item2.is_amendment and item2.document_year == 2023 and item2.text.startswith("2. In the E-Waste")


def test_only_the_instruction_that_makes_the_change_carries_the_operation(jan):
    refs = by_ref(jan)
    assert set(refs) == {"Preamble", "Amendment item 1", "Amendment item 2"}
    assert refs["Preamble"].amendment_operations == [] and refs["Amendment item 1"].amendment_operations == []
    assert sum(len(c.amendment_operations) for c in jan) == 1


@pytest.mark.parametrize("width", [60, 90, 140, 1000])
def test_the_result_does_not_depend_on_how_the_pdf_wraps_its_lines(width):
    item2 = by_ref(jan_clauses(width=width))["Amendment item 2"]
    assert item2.amendment_operations == [INSERT_36_37] and item2.amends_rules == ["16"]


# ---------------------------------------------------------------- July 2023, item 7 (real fixture)
def test_july_item_7_omits_entry_37_from_schedule_ii(july):
    item7 = by_ref(july)["Amendment item 7"]
    assert item7.amendment_operations == [OMIT_37]
    operation = item7.amendment_operations[0]
    assert (operation.operation, operation.target_type, operation.schedule, operation.entries) == \
        ("OMIT", "schedule_entry", "Schedule II", [37])
    assert item7.amends_rules == ["Schedule II"]             # unchanged


def test_july_instruction_clauses_and_inserted_schedule_chunks(july):
    refs = {c.clause_ref: c for c in july if not c.schedule}
    assert [refs[f"Amendment item {n}"].amendment_operations for n in (2, 3, 4, 5, 6)] == [[]] * 5
    assert refs["Amendment item 8"].amendment_operations == []
    assert refs["Amendment item 8"].introduces_schedules == ["Schedule II-A", "Schedule II-B", "Schedule II-C"]
    assert refs["Preamble"].amendment_operations == []
    # The operations never land on the text chunks of the inserted schedules.
    assert all(c.amendment_operations == [] for c in july if c.schedule)
    assert sum(len(c.amendment_operations) for c in july) == 1


def test_july_item_7_wording_is_recognised_without_the_real_fixture():
    # Same instruction wording, placed as item 3 of a small notification (no PDF cleaning involved).
    pages = [PageText(1, "\n".join(["1. (1) Short title.", "2. In rule 5, after clause (3), a clause is inserted.",
                                    "3. " + JULY_ITEM_7.split(". ", 1)[1]]))]
    item3 = by_ref(parse_document(jan_info(), pages))["Amendment item 3"]
    assert item3.amendment_operations == [OMIT_37] and item3.amends_rules == ["Schedule II"]
    assert by_ref(parse_document(jan_info(), pages))["Amendment item 2"].amendment_operations == []


# ---------------------------------------------------------------- the extraction function itself
def test_extraction_works_on_text_only_and_reports_each_operation_once():
    assert find_schedule_entry_operations(JAN_ITEM_2) == [INSERT_36_37]
    assert find_schedule_entry_operations(JULY_ITEM_7) == [OMIT_37]
    assert find_schedule_entry_operations(JAN_ITEM_2 + " " + JAN_ITEM_2) == [INSERT_36_37]       # not repeated
    assert find_schedule_entry_operations(JAN_ITEM_2 + " " + JULY_ITEM_7) == [INSERT_36_37, OMIT_37]   # text order


@pytest.mark.parametrize("text", [
    "3. In Schedule-II to the said rules, the entry 37 shall be omitted.",                         # wording not confirmed
    "7. In Schedule-II A to the said rules, in the Table, S.No. 5 and the entries relating thereto shall be omitted.",
    "7. In Schedule-II to the said rules, in the Table, S.No. 5 and 6 and the entries relating thereto shall be omitted.",
    "2. In Schedule - II, after Sl. No. 35 and entries relating thereto, the following Sl. Nos. and entries shall be "
    "inserted, namely: - ‘‘40. Lead in widgets.’’.",                                                # does not follow 35
    "2. In rule 16, in sub-rule (5), for the words ‘‘a’’, the words ‘‘b’’ shall be substituted.",
    "8. After Schedule - II to the said rules, the following Schedules shall be inserted, namely: -",
    "2. In rule 5 of the said rules, after clause (3), the following clause shall be inserted, namely: -",
])
def test_wordings_that_are_not_supported_produce_no_operation(text):
    assert find_schedule_entry_operations(text) == []


# ---------------------------------------------------------------- an item split into several pieces
SPLIT_ITEM_2 = [
    "2. In the E-Waste (Management) Rules, 2022, -",
    "(i) in rule 16, in sub-rule (5), for the words ‘‘in the product user documentation’’, the words ‘‘as and when "
    "required by the Central Pollution Control Board’’ shall be substituted",
    "and the said sub-rule shall be read accordingly for all purposes of these rules and of every notification "
    "issued under them;",
    "(ii) in Schedule - II, after Sl. No. 35 and entries relating thereto, the following Sl. Nos. and entries shall "
    "be inserted, namely: -",
    "‘‘36. Cadmium and lead in Solar panels/cells, solar Photovoltaic panels/cells/modules as listed in Schedule - I",
    "37. Lead in Medical Devices (with the exception of all implanted and infected products) as listed in "
    "Schedule - I.’’.",
]
SPLIT_LEAD_ITEM_2 = [      # the operation is in the FIRST line, which the parser repeats at the top of every piece
    "2. In Schedule-II to the said rules, in the Table, S.No. 37 and the entries relating thereto shall be omitted, and -",
    "(a) the first of two long follow-up provisions, written out in enough words that this group clearly passes the "
    "two hundred character mark which makes the parser start a new piece at the next lettered provision;",
    "(b) the second follow-up provision.",
]


def split_clauses(item_lines, max_chars=300):
    pages = [PageText(1, "\n".join(["1. (1) These rules may be called the Test (Amendment) Rules, 2023."] + item_lines))]
    return [c for c in parse_document(jan_info(), pages, max_chars) if c.clause_ref.startswith("Amendment item 2")]


def test_an_item_split_into_pieces_reports_each_operation_once():
    pieces = split_clauses(SPLIT_ITEM_2)
    assert len(pieces) >= 2 and [c.clause_ref for c in pieces][:2] == ["Amendment item 2", "Amendment item 2 [part 2]"]
    assert [op for c in pieces for op in c.amendment_operations] == [INSERT_36_37]
    assert pieces[0].amendment_operations == [INSERT_36_37]            # stored on the first piece
    assert all(c.amendment_operations == [] for c in pieces[1:])


def test_a_lead_in_line_repeated_in_every_piece_does_not_repeat_the_operation():
    pieces = split_clauses(SPLIT_LEAD_ITEM_2)
    assert len(pieces) >= 2
    assert all("S.No. 37 and the entries relating thereto shall be omitted" in c.text for c in pieces)   # really repeated
    assert [op for c in pieces for op in c.amendment_operations] == [OMIT_37]
    assert pieces[0].amendment_operations == [OMIT_37] and all(c.amendment_operations == [] for c in pieces[1:])


# ---------------------------------------------------------------- old data, saving and loading
OLD_CLAUSE = {"clause_id": "x", "doc_id": "d", "document_name": "N", "document_date": None, "document_year": 2023,
              "is_amendment": True, "clause_ref": "Amendment item 9", "text": "t", "page_start": 1, "page_end": 1}


def test_old_clause_data_without_the_field_still_loads():
    clause = Clause.from_dict(OLD_CLAUSE)
    assert clause.amendment_operations == []
    assert Clause.from_dict({**OLD_CLAUSE, "amendment_operations": None}).amendment_operations == []
    assert Clause.from_dict({**OLD_CLAUSE, "unknown_future_field": 1}) == clause           # unknown keys are ignored


def test_operations_survive_a_dict_and_json_round_trip(jan):
    item2 = by_ref(jan)["Amendment item 2"]
    payload = json.loads(json.dumps(item2.to_dict()))
    assert payload["amendment_operations"] == [
        {"operation": "INSERT", "target_type": "schedule_entry", "schedule": "Schedule II", "entries": [36, 37]}]
    loaded = Clause.from_dict(payload)
    assert loaded == item2 and isinstance(loaded.amendment_operations[0], AmendmentOperation)
    assert AmendmentOperation.from_dict({**OMIT_37.to_dict(), "extra": 1}) == OMIT_37


def test_an_old_clauses_json_file_still_loads_through_the_pipeline(test_settings):
    test_settings.processed_dir.mkdir(parents=True)
    test_settings.clauses_path.write_text(json.dumps({"generated_at": "2026-11-26T00:00:00+00:00",
                                                      "clauses": [OLD_CLAUSE, {**OLD_CLAUSE, "clause_id": "y"}]}),
                                          encoding="utf-8")
    loaded = load_clauses(test_settings)
    assert [c.clause_id for c in loaded] == ["x", "y"] and all(c.amendment_operations == [] for c in loaded)


def test_save_processed_and_load_clauses_round_trip(jan, test_settings):
    save_processed(IngestionReport(documents=[jan_info()], clauses=jan), test_settings)
    assert load_clauses(test_settings) == jan
    saved = json.loads(test_settings.clauses_path.read_text(encoding="utf-8"))["clauses"]
    assert [c["amendment_operations"] for c in saved if c["clause_ref"] == "Amendment item 2"] == [
        [{"operation": "INSERT", "target_type": "schedule_entry", "schedule": "Schedule II", "entries": [36, 37]}]]
    assert (test_settings.processed_dir / "clauses_review.csv").is_file()


# ---------------------------------------------------------------- the review CSV
def test_review_csv_shows_the_new_column_and_keeps_the_old_ones(jan, tmp_path):
    write_review_csv(jan, tmp_path / "review.csv")
    with (tmp_path / "review.csv").open(encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        assert reader.fieldnames == ["document", "doc_id", "clause_ref", "rule_heading", "pdf_pages", "characters",
                                     "amends_rules", "schedule", "amendment_item", "amendment_operations", "text"]
    by_clause = {r["clause_ref"]: r for r in rows}
    assert by_clause["Amendment item 2"]["amendment_operations"] == "INSERT schedule_entry Schedule II: 36, 37"
    assert by_clause["Amendment item 2"]["amends_rules"] == "16"
    assert by_clause["Amendment item 1"]["amendment_operations"] == "" and by_clause["Preamble"]["amendment_operations"] == ""


def test_review_csv_lists_several_operations_of_one_clause(tmp_path):
    clause = Clause.from_dict({**OLD_CLAUSE, "amendment_operations": [INSERT_36_37.to_dict(), OMIT_37.to_dict()]})
    write_review_csv([clause], tmp_path / "review.csv")
    row = next(csv.DictReader((tmp_path / "review.csv").open(encoding="utf-8-sig")))
    assert row["amendment_operations"] == "INSERT schedule_entry Schedule II: 36, 37 | OMIT schedule_entry Schedule II: 37"


# ---------------------------------------------------------------- nothing else changes
def test_original_rules_never_get_operations(clauses):
    assert all(c.amendment_operations == [] for c in clauses)


def test_the_knowledge_graph_is_not_affected_by_the_new_metadata(jan, july):
    """Kept under its original name. Before schedule-entry nodes existed this asserted that the graph was identical
    with and without ``amendment_operations``. The graph builder now deliberately turns the operations into
    ``schedule_entry`` nodes and edges, so this asserts that EXACTLY those are added - entries 36 and 37 of Schedule II,
    two PART_OF edges, two INSERTS_ENTRY edges (January item 2) and one OMITS_ENTRY edge (July item 7) - and that every
    other node, edge, attribute and counter is unchanged."""
    original = parse_document(
        DocumentInfo(doc_id="ewaste_rules_2022", document_name="E-Waste (Management) Rules, 2022", file_name="o.pdf",
                     document_year=2022),
        [PageText(1, "1. Short title. - (1) These rules apply.\n5. Duties of maker. - (1) A maker shall act.\n"
                     "SCHEDULE - II\nItem A\nItem B")])
    with_operations = build_knowledge_graph(original + jan + july)
    without_operations = build_knowledge_graph(
        original + [dataclasses.replace(c, amendment_operations=[]) for c in jan + july])

    schedule_ii = "rule:ewaste_rules_2022:Schedule II"
    entries = {f"entry:ewaste_rules_2022:Schedule II:{number}" for number in (36, 37)}
    january_item_2 = "clause:" + next(c.clause_id for c in jan if c.clause_ref == "Amendment item 2")
    july_item_7 = "clause:" + next(c.clause_id for c in july if c.clause_ref == "Amendment item 7")

    # Exactly two entry nodes are added ...
    new_nodes = set(with_operations.nodes) - set(without_operations.nodes)
    assert new_nodes == entries
    assert all(with_operations.nodes[n]["node_type"] == "schedule_entry" for n in new_nodes)
    # ... and every existing node is still there with identical attributes.
    assert set(without_operations.nodes) <= set(with_operations.nodes)
    assert all(with_operations.nodes[n] == data for n, data in without_operations.nodes(data=True))

    # Exactly two PART_OF edges and three operation edges are added, and nothing else.
    new_edges = set(with_operations.edges(keys=True)) - set(without_operations.edges(keys=True))
    part_of = {e for e in new_edges if e[2] == "PART_OF"}
    operations = {e for e in new_edges if e[2] in ("INSERTS_ENTRY", "OMITS_ENTRY")}
    assert part_of == {(entry, schedule_ii, "PART_OF") for entry in entries}
    assert operations == {(january_item_2, "entry:ewaste_rules_2022:Schedule II:36", "INSERTS_ENTRY"),
                          (january_item_2, "entry:ewaste_rules_2022:Schedule II:37", "INSERTS_ENTRY"),
                          (july_item_7, "entry:ewaste_rules_2022:Schedule II:37", "OMITS_ENTRY")}
    assert len(part_of) == 2 and len(operations) == 3 and new_edges == part_of | operations

    # Every unrelated existing relationship (all edge types, with attributes) and the graph counters are unchanged.
    old = {(u, v, k): d for u, v, k, d in without_operations.edges(keys=True, data=True)}
    new = {(u, v, k): d for u, v, k, d in with_operations.edges(keys=True, data=True)}
    assert old and set(old) <= set(new) and all(new[edge] == data for edge, data in old.items())
    for key in ("AMENDS", "INTRODUCES", "INSERTED_AFTER"):
        assert any(e[2] == key for e in old), f"no {key} edges in this fixture, so the check would prove nothing"
    assert with_operations.graph == without_operations.graph


# ---------------------------------------------------------------- the inserted entries end where the quotation ends
INSERT_HEAD = (
    "2. In the E-Waste (Management) Rules, 2022, - (i) in rule 16, in sub-rule (5), for the words ‘‘a’’, the words "
    "‘‘b’’ shall be substituted; (ii) in Schedule - II, after Sl. No. 35 and entries relating thereto, the following "
    "Sl. Nos. and entries shall be inserted, namely: - ")
QUOTED_36_37 = ("‘‘36. Cadmium and lead in Solar panels/cells as listed in Schedule - I 37. Lead in Medical Devices as "
                "listed in Schedule - I.’’.")


def test_numbered_text_after_the_closing_quotation_marks_is_not_an_inserted_entry():
    # 38 would continue the run 36, 37, so only the end of the quotation can tell it is not an inserted entry.
    text = INSERT_HEAD + QUOTED_36_37 + " 38. Some unrelated provision."
    assert find_schedule_entry_operations(text) == [INSERT_36_37]


def test_several_numbered_items_in_a_later_sub_instruction_are_not_inserted_entries():
    text = (INSERT_HEAD + QUOTED_36_37 + " (iii) in rule 20, the following shall apply: 38. First unrelated provision "
            "39. Second unrelated provision.")
    assert find_schedule_entry_operations(text) == [INSERT_36_37]


def test_numbered_text_after_the_quotation_is_ignored_when_the_whole_item_is_parsed():
    lines = ["1. (1) These rules may be called the Test (Amendment) Rules, 2023."] + _wrap(
        INSERT_HEAD + QUOTED_36_37 + " 38. Some unrelated provision.", 80)
    item2 = by_ref(parse_document(jan_info(), [PageText(1, "\n".join(lines))]))["Amendment item 2"]
    assert item2.amendment_operations == [INSERT_36_37]
    assert item2.amends_rules == ["16"]                       # unchanged by the extractor


@pytest.mark.parametrize("quoted", [
    "‘‘36. Cadmium in alpha panels 37. Lead in beta devices.’’.",     # ‘‘ ... ’’  (as in the real January text)
    "“36. Cadmium in alpha panels 37. Lead in beta devices.”.",       # “ ... ”
    '"36. Cadmium in alpha panels 37. Lead in beta devices."',         # " ... "
    "''36. Cadmium in alpha panels 37. Lead in beta devices.''.",     # '' ... ''
])
def test_the_end_is_found_for_each_style_of_quotation_marks(quoted):
    assert find_schedule_entry_operations(INSERT_HEAD + quoted + " 38. Some unrelated provision.") == [INSERT_36_37]
    assert find_schedule_entry_operations(INSERT_HEAD + quoted) == [INSERT_36_37]


def test_quotation_marks_and_apostrophes_inside_an_entry_do_not_end_the_entries_early():
    quoted = "‘‘36. Lead in “solar” panels 37. The producer’s own equipment as listed in Schedule - I.’’."
    assert find_schedule_entry_operations(INSERT_HEAD + quoted + " 38. Some unrelated provision.") == [INSERT_36_37]


def test_every_entry_inside_the_quotation_is_kept():
    quoted = "‘‘36. Alpha devices 37. Beta devices 38. Gamma devices.’’."
    assert find_schedule_entry_operations(INSERT_HEAD + quoted + " 39. Some unrelated provision.") == [
        AmendmentOperation("INSERT", "schedule_entry", "Schedule II", [36, 37, 38])]


def test_an_unterminated_quotation_is_read_to_the_end_of_the_text():
    # The closing quotation marks were lost in extraction: the entries are still found.
    assert find_schedule_entry_operations(INSERT_HEAD + "‘‘36. Alpha devices 37. Beta devices.") == [INSERT_36_37]


def test_entries_that_are_not_quoted_produce_no_operation():
    assert find_schedule_entry_operations(INSERT_HEAD + "36. Alpha devices 37. Beta devices.") == []
