"""Schedule-aware amendment parsing: schedules inserted by an amendment (e.g. Schedule II-A / II-B / II-C).

Synthetic fixtures copy only the *shape* of the real July 2023 notification: an instruction that inserts
schedules, whose entries are numbered so that they collide with the next instruction numbers. The real
fixture (tests/real_july2023_amendment.py) is the extracted text of G.S.R. 534(E).
"""
import csv
import re
from pathlib import Path

import pytest

from src.ingestion.clause_parser import _join, _schedule_label, parse_document
from src.ingestion.pdf_extractor import build_document_info
from src.ingestion.pdf_extractor import PageText
from src.ingestion.text_cleaner import clean_pages
from src.knowledge_graph.graph_builder import (
    build_knowledge_graph, clause_node, load_graph, rule_node, save_graph,
)
from src.pipeline import write_review_csv
from src.schemas import Clause, DocumentInfo
from tests.real_july2023_amendment import PAGES as JULY_PAGES

DOC = "test_second_amendment_2099"

# Instructions 1-4; item 4 inserts three schedules. Entries 5, 6, 7 of Schedule II-A and entries 8, 9 of
# Schedule II-C use exactly the numbers a sequential parser expects for instructions 5, 6, 7, 8, 9.
SYN_PAGES = [
    PageText(1, "\n".join([
        "1. (1) These rules may be called the Test (Second Amendment) Rules, 2099.",
        "2. In rule 5 of the said rules, after clause (3), the following clause shall be inserted, namely: -",
        "“ (4) ensure test things under rule 9.”.",
        "3. In Schedule-II to the said rules, in the Table, S.No. 9 and the entries relating thereto shall be omitted.",
        "4. After Schedule - II to the said rules, the following Schedules shall be inserted, namely: -",
        "‘‘Schedule-II A",
        "[See rules 6(3), 6(13)]",
        "Sl. No. Categories of equipment",
        "1. Lead in alpha devices.",
        "2. Lead in beta devices.",
        "3. Lead in gamma devices.",
        "4. Lead in delta devices.",
    ])),
    PageText(2, "\n".join([
        "5. Lead in epsilon devices.",
        "6. Lead in zeta devices.",
        "7. Lead in last entry of A.",
        "SCHEDULE – II B",
        "[See rule 6 (2)]",
        "Sl. No. Categories Code",
        "1. Centralized widgets ITEW1",
        "2. Personal widgets ITEW2",
    ])),
    PageText(3, "\n".join([
        "3. Printers ITEW3",
        "SCHEDULE – II C",
        "[See rules 6 (2A) and 6 (2B)]",
        "1. Tablets ITEW19",
        "2. Phablets ITEW20",
        "8. Routers ITEW22",
        "9. Last entry of C ITEW23’’.",
    ])),
]
SYN_LINES = [line for page in SYN_PAGES for line in page.text.split("\n")]


def info(name="Test Second Amendment Rules, 2099"):
    return DocumentInfo(doc_id=DOC, document_name=name, file_name=f"{DOC}.pdf", document_year=2099,
                        is_amendment=True, amends_document_ids=["test_original"])


@pytest.fixture()
def parsed():
    return parse_document(info(), SYN_PAGES)


def schedule_records(clauses, label):
    return [c for c in clauses if c.schedule == label]


def schedule_text(clauses, label):
    return " ".join(c.text for c in schedule_records(clauses, label))


# ---------------------------------------------------------------- 1-3 each schedule: heading and entries
def test_schedule_ii_a_heading_and_entries(parsed):
    text = schedule_text(parsed, "Schedule II-A")
    assert text.startswith("‘‘Schedule-II A [See rules 6(3), 6(13)] Sl. No. Categories of equipment")
    assert [int(n) for n in re.findall(r"(?:^|\s)(\d)\.\s", text)] == [1, 2, 3, 4, 5, 6, 7]
    assert text.endswith("7. Lead in last entry of A.")


def test_schedule_ii_b_heading_and_entries(parsed):
    text = schedule_text(parsed, "Schedule II-B")
    assert text.startswith("SCHEDULE – II B [See rule 6 (2)]")
    assert [int(n) for n in re.findall(r"(?:^|\s)(\d)\.\s", text)] == [1, 2, 3]
    assert text.endswith("3. Printers ITEW3")


def test_schedule_ii_c_heading_and_entries(parsed):
    text = schedule_text(parsed, "Schedule II-C")
    assert text.startswith("SCHEDULE – II C [See rules 6 (2A) and 6 (2B)]")
    assert [int(n) for n in re.findall(r"(?:^|\s)(\d)\.\s", text)] == [1, 2, 8, 9]
    assert text.endswith("9. Last entry of C ITEW23’’.")


# ---------------------------------------------------------------- 4-5 mixed region + collision numbers
def test_the_boundary_regions_are_split_at_the_real_headings(parsed):
    # The last entry of II-A, the whole heading and entries of II-B and the start of II-C sit next to
    # each other in the source (like Amendment item 24 of the real notification).
    a, b, c = (schedule_text(parsed, s) for s in ("Schedule II-A", "Schedule II-B", "Schedule II-C"))
    assert "7. Lead in last entry of A." in a and "SCHEDULE" not in a
    assert b.count("SCHEDULE") == 1 and "Lead in last entry of A" not in b and "Tablets" not in b
    assert c.count("SCHEDULE") == 1 and "Printers" not in c
    assert not any(len(re.findall(r"SCHEDULE|Schedule-II A", c.text)) > 1 for c in parsed if c.schedule)


def test_entries_numbered_like_the_next_instruction_are_not_amendment_items(parsed):
    refs = [c.clause_ref for c in parsed if not c.schedule]
    assert refs == ["Amendment item 1", "Amendment item 2", "Amendment item 3", "Amendment item 4"]   # no preamble text here
    assert not any(re.fullmatch(r"Amendment item ([5-9]|\d\d)", c.clause_ref) for c in parsed)


# ---------------------------------------------------------------- 6 exact text preservation
@pytest.mark.parametrize("max_chars", [150, 300, 1200])
def test_schedule_segments_in_source_order_reproduce_the_source_exactly(max_chars):
    clauses = parse_document(info(), SYN_PAGES, max_chars=max_chars)
    start = next(i for i, line in enumerate(SYN_LINES) if line.startswith("4. After Schedule"))
    instruction = next(c for c in clauses if c.clause_ref == "Amendment item 4")
    rebuilt = " ".join([instruction.text] + [c.text for c in clauses if c.schedule])
    assert rebuilt == _join(SYN_LINES[start:])                 # nothing missing, nothing duplicated, same order
    assert [c.schedule for c in clauses if c.schedule] == sorted(
        (c.schedule for c in clauses if c.schedule), key=["Schedule II-A", "Schedule II-B", "Schedule II-C"].index)


# ---------------------------------------------------------------- 7 provenance
def test_document_id_pages_and_item_traceability(parsed):
    assert all(c.doc_id == DOC and c.is_amendment and c.document_year == 2099 for c in parsed)
    assert all(c.amends_document_ids == ["test_original"] for c in parsed)
    pages = {s: (min(c.page_start for c in schedule_records(parsed, s)), max(c.page_end for c in schedule_records(parsed, s)))
             for s in ("Schedule II-A", "Schedule II-B", "Schedule II-C")}
    assert pages == {"Schedule II-A": (1, 2), "Schedule II-B": (2, 3), "Schedule II-C": (3, 3)}
    assert {c.amendment_item for c in parsed if c.schedule} == {"Amendment item 4"}
    assert {s: schedule_records(parsed, s)[0].insert_after_schedule for s in ("Schedule II-A", "Schedule II-B", "Schedule II-C")} == \
        {"Schedule II-A": "Schedule II", "Schedule II-B": "Schedule II-A", "Schedule II-C": "Schedule II-B"}


def test_chunk_page_ranges_follow_their_own_lines_and_ids_are_stable():
    clauses = parse_document(info(), SYN_PAGES, max_chars=80)
    a = schedule_records(clauses, "Schedule II-A")
    assert len(a) > 2 and a[0].page_start == 1 and a[-1].page_end == 2
    assert [c.page_start for c in a] == sorted(c.page_start for c in a)
    ids = [c.clause_id for c in clauses]
    assert len(ids) == len(set(ids)) and ids == [c.clause_id for c in parse_document(info(), SYN_PAGES, max_chars=80)]
    assert a[0].clause_id == f"{DOC}::schedule_ii_a" and a[1].clause_ref == "Schedule II-A [part 2]"


# ---------------------------------------------------------------- heading detection
@pytest.mark.parametrize("line,label", [
    ("‘‘Schedule-II A", "Schedule II-A"), ("SCHEDULE – II B", "Schedule II-B"), ("Schedule - II C", "Schedule II-C"),
    ("SCHEDULE – II C", "Schedule II-C"), ("Schedule-IIA", "Schedule II-A"), ("SCHEDULE - VI", "Schedule VI"),
    ("“Schedule III", "Schedule III"),
])
def test_schedule_heading_variations(line, label):
    assert _schedule_label(line) == label


@pytest.mark.parametrize("line", [
    "Schedule – II B placed in the market on or before the 1st", "specified in Schedule II",
    "(b) in sub-rule (3) and sub-rule (13), after the words “Schedule II”, the words “and Schedule II A” shall be",
    "In Schedule-II to the said rules, in the Table, S.No. 37 and the entries relating thereto shall be omitted.",
    "Sl. No. Categories",
])
def test_sentences_that_mention_a_schedule_are_not_headings(line):
    assert _schedule_label(line) is None


def test_a_schedule_heading_outside_any_insertion_is_not_split_off():
    pages = [PageText(1, "1. (1) These rules may be called the X Rules, 2099.\n"
                         "2. In rule 5, after the words “as per”, the words “the table in\nSchedule – II B\nof these rules” shall be inserted.")]
    clauses = parse_document(info(), pages)
    assert not any(c.schedule for c in clauses)
    assert "Schedule – II B" in next(c for c in clauses if c.clause_ref == "Amendment item 2").text


# ---------------------------------------------------------------- 9 numbered-rule amendment links unchanged
def test_numbered_rule_amendment_links_are_unchanged(parsed):
    by_ref = {c.clause_ref: c for c in parsed if not c.schedule}
    assert by_ref["Amendment item 2"].amends_rules == ["5"]            # "rule 9" sits in the quoted text: not a target
    assert by_ref["Amendment item 3"].amends_rules == ["Schedule II"]  # a real amendment of Schedule II
    assert by_ref["Amendment item 4"].amends_rules == []               # only gives the position: no false AMENDS
    assert by_ref["Amendment item 4"].introduces_schedules == ["Schedule II-A", "Schedule II-B", "Schedule II-C"]
    assert all(c.amends_rules == [] for c in parsed if c.schedule)


# ---------------------------------------------------------------- 8 graph
@pytest.fixture()
def graph(parsed):
    original = parse_document(
        DocumentInfo(doc_id="test_original", document_name="Test Rules, 2098", file_name="o.pdf", document_year=2098),
        [PageText(1, "1. Short title. - (1) These rules apply.\n5. Duties of maker. - (1) A maker shall act.\n"
                     "SCHEDULE - II\nItem A\nItem B")])
    return build_knowledge_graph(original + parsed)


def node_edges(graph, node, key, direction):
    edges = graph.in_edges(node, keys=True) if direction == "in" else graph.out_edges(node, keys=True)
    return sorted((u if direction == "in" else v) for u, v, k in edges if k == key)


def test_graph_has_three_distinct_schedule_nodes(graph):
    labels = {"Schedule II-A", "Schedule II-B", "Schedule II-C"}
    nodes = {graph.nodes[n]["rule_number"]: n for n, d in graph.nodes(data=True)
             if d.get("inserted_by_amendment")}
    assert set(nodes) == labels and len(set(nodes.values())) == 3
    assert all(graph.nodes[n]["is_schedule"] and graph.nodes[n]["doc_id"] == DOC for n in nodes.values())
    assert graph.nodes[rule_node("test_original", "Schedule II")]["is_schedule"]
    assert not graph.nodes[rule_node("test_original", "5")]["is_schedule"]


def test_each_schedule_record_belongs_to_exactly_its_own_schedule_node(graph, parsed):
    for label in ("Schedule II-A", "Schedule II-B", "Schedule II-C"):
        expected = sorted(clause_node(c.clause_id) for c in parsed if c.schedule == label)
        assert node_edges(graph, rule_node(DOC, label), "PART_OF", "in") == expected
    for c in parsed:
        if c.schedule:
            targets = [v for _, v, k in graph.out_edges(clause_node(c.clause_id), keys=True) if k == "PART_OF"]
            assert targets == [rule_node(DOC, c.schedule)]


def test_instruction_introduces_the_schedules_and_they_follow_each_other(graph):
    item4 = clause_node(f"{DOC}::amendment_item_4")
    assert node_edges(graph, item4, "INTRODUCES", "out") == sorted(
        rule_node(DOC, s) for s in ("Schedule II-A", "Schedule II-B", "Schedule II-C"))
    assert node_edges(graph, rule_node(DOC, "Schedule II-A"), "INSERTED_AFTER", "out") == [rule_node("test_original", "Schedule II")]
    assert node_edges(graph, rule_node(DOC, "Schedule II-B"), "INSERTED_AFTER", "out") == [rule_node(DOC, "Schedule II-A")]
    assert node_edges(graph, rule_node(DOC, "Schedule II-C"), "INSERTED_AFTER", "out") == [rule_node(DOC, "Schedule II-B")]
    assert graph.graph["unresolved_schedule_anchors"] == 0


def test_no_false_amends_edges_and_existing_amends_edges_are_preserved(graph):
    amends = sorted((graph.nodes[u]["label"], graph.nodes[v]["rule_number"]) for u, v, k in graph.edges(keys=True) if k == "AMENDS")
    assert amends == [("Amendment item 2", "5"), ("Amendment item 3", "Schedule II")]
    for label in ("Schedule II-A", "Schedule II-B", "Schedule II-C"):
        assert node_edges(graph, rule_node(DOC, label), "AMENDS", "in") == []


def test_unresolvable_anchor_is_counted_and_graph_round_trips(parsed, tmp_path):
    graph = build_knowledge_graph(parsed)                      # the original Schedule II is not in this graph
    assert graph.graph["unresolved_schedule_anchors"] == 1     # II-A has no resolvable anchor; II-B/II-C chain to II-A/II-B
    save_graph(graph, tmp_path / "g.json")
    loaded = load_graph(tmp_path / "g.json")
    assert loaded.number_of_edges() == graph.number_of_edges()
    assert loaded.nodes[rule_node(DOC, "Schedule II-C")]["inserted_by_amendment"] is True


# ---------------------------------------------------------------- 10 originals unchanged / compatibility
def test_original_documents_do_not_get_schedule_metadata(clauses):
    assert all(c.schedule is None and c.amendment_item is None and c.insert_after_schedule is None
               and c.introduces_schedules == [] for c in clauses if not c.is_amendment)
    assert any(c.rule_number == "Schedule I" for c in clauses)             # the fixture still has its Schedule I


def test_original_schedule_heading_text_is_not_treated_as_an_amendment_schedule():
    text = "1. Short title. - (1) These rules apply.\nSCHEDULE - II\n‘‘Schedule-II A\n[See rule 6]\n1. Item one.\n2. Item two."
    original = DocumentInfo(doc_id="o", document_name="O Rules, 2098", file_name="o.pdf", document_year=2098)
    clauses = parse_document(original, [PageText(1, text)])
    assert {c.rule_number for c in clauses if c.rule_number and c.rule_number.startswith("Schedule")} == {"Schedule II"}
    assert all(c.schedule is None for c in clauses)


def test_old_saved_clauses_still_load_and_new_fields_round_trip(parsed):
    old = {"clause_id": "x", "doc_id": "d", "document_name": "N", "document_date": None, "document_year": 2023,
           "is_amendment": True, "clause_ref": "Amendment item 9", "text": "t", "page_start": 1, "page_end": 1}
    clause = Clause.from_dict(old)
    assert clause.schedule is None and clause.introduces_schedules == [] and clause.insert_after_schedule is None
    schedule = schedule_records(parsed, "Schedule II-C")[0]
    assert Clause.from_dict(schedule.to_dict()) == schedule
    assert schedule.search_text().startswith("Schedule II-C. ")        # every chunk keeps its schedule label


def test_review_csv_shows_the_schedule_columns(parsed, tmp_path):
    write_review_csv(parsed, tmp_path / "review.csv")
    rows = list(csv.DictReader((tmp_path / "review.csv").open(encoding="utf-8-sig")))
    row = next(r for r in rows if r["clause_ref"] == "Schedule II-B")
    assert row["schedule"] == "Schedule II-B" and row["amendment_item"] == "Amendment item 4"
    assert next(r for r in rows if r["clause_ref"] == "Amendment item 2")["schedule"] == ""


# ---------------------------------------------------------------- REAL July 2023 text (G.S.R. 534(E))
@pytest.fixture(scope="module")
def july():
    cleaned = clean_pages([PageText(n, text) for n, text in JULY_PAGES])
    meta = build_document_info(Path("ewaste_amendment_2023_jul.pdf"), cleaned, {"amends_document_ids": ["ewaste_rules_2022"]})
    return meta, cleaned, parse_document(meta, cleaned)


def entries(text):
    return [int(n) for n in re.findall(r"(?:^|\s)(\d{1,2})\.\s", text)]


def test_real_july_notification_is_detected_as_an_amendment(july):
    meta, _, _ = july
    assert meta.is_amendment and meta.document_name == "E-Waste (Management) Second Amendment Rules, 2023"
    assert meta.document_date == "2023-07-24"


def test_real_items_9_to_85_are_no_longer_amendment_items(july):
    _, _, clauses = july
    refs = [c.clause_ref for c in clauses if not c.schedule]
    assert refs == ["Preamble"] + [f"Amendment item {n}" for n in range(1, 9)]
    assert len(clauses) == 18


def test_real_schedule_ii_a_entries_1_to_24(july):
    text = schedule_text(july[2], "Schedule II-A")
    assert text.startswith("‘‘Schedule-II A [See rules 16(3), 16(13)] Applications exempted")
    assert entries(text) == list(range(1, 25))
    assert "9. Lead and cadmium in ion selective electrodes" in text            # was Amendment item 9
    assert text.endswith("24. Cadmium in X-ray measurement filters.")           # was the start of Amendment item 24


def test_real_schedule_ii_b_heading_and_entries(july):
    text = schedule_text(july[2], "Schedule II-B")
    assert text.startswith("SCHEDULE – II B [See rule 16 (2)] Categories of electrical and electronic equipment")
    assert entries(text) == list(range(1, 22))
    assert text.endswith("21. Fluorescent and other Mercury containing lamps CEEW5")
    assert "Cadmium in X-ray" not in text and "Digital camera" not in text


def test_real_schedule_ii_c_runs_from_its_heading_through_item_85(july):
    text = schedule_text(july[2], "Schedule II-C")
    assert text.startswith("SCHEDULE – II C [See rules 16 (2A) and 16 (2B)]")
    assert entries(text) == list(range(1, 86))                                  # entries 25-85 are Schedule II-C entries
    assert "25. Digital camera CEEW19" in text and text.endswith("85. Equipment having electrical and electronic components LIW2’’.")
    assert "Fluorescent and other Mercury containing lamps" not in text


def test_real_mixed_region_of_old_item_24_is_split_into_three_schedules(july):
    clauses = july[2]
    holder = lambda needle: {c.schedule for c in clauses if c.schedule and needle in c.text}
    assert holder("24. Cadmium in X-ray measurement filters.") == {"Schedule II-A"}
    assert holder("SCHEDULE – II B") == {"Schedule II-B"} and holder("SCHEDULE – II C") == {"Schedule II-C"}
    assert holder("1. Centralized data processing: Mainframes, Minicomputers ITEW1") == {"Schedule II-B"}
    assert holder("24. Other lighting or equipment for the purpose of spreading or controlling light excluding filament bulbs CEEW18") == {"Schedule II-C"}


def test_real_text_is_preserved_exactly_in_source_order(july):
    _, cleaned, clauses = july
    flat = [line.strip() for page in cleaned for line in page.text.split("\n") if line.strip()]
    start = next(i for i, line in enumerate(flat) if re.match(r"8\.\s+After Schedule", line))
    instruction = next(c for c in clauses if c.clause_ref == "Amendment item 8")
    rebuilt = " ".join([instruction.text] + [c.text for c in clauses if c.schedule])
    assert rebuilt == _join(flat[start:]) and len(rebuilt) > 9000
    assert not any(t in c.text for c in clauses for t in ("F. No.", "NARESH", "Uploaded by", "Digitally", "principal rules were published"))


def test_real_page_provenance_and_item_traceability(july):
    _, _, clauses = july
    span = lambda label: (min(c.page_start for c in schedule_records(clauses, label)),
                          max(c.page_end for c in schedule_records(clauses, label)))
    assert span("Schedule II-A") == (8, 9) and span("Schedule II-B") == (9, 10) and span("Schedule II-C") == (10, 13)
    assert all(c.doc_id == "ewaste_amendment_2023_jul" and c.document_year == 2023 for c in clauses)
    assert {c.amendment_item for c in clauses if c.schedule} == {"Amendment item 8"}
    c_records = schedule_records(clauses, "Schedule II-C")
    assert [c.page_start for c in c_records] == sorted(c.page_start for c in c_records)
    assert [c.clause_ref for c in c_records] == ["Schedule II-C"] + [f"Schedule II-C [part {n}]" for n in range(2, len(c_records) + 1)]


def test_real_numbered_rule_links_and_graph(july):
    _, _, clauses = july
    by_ref = {c.clause_ref: c for c in clauses if not c.schedule}
    assert [by_ref[f"Amendment item {n}"].amends_rules for n in range(2, 8)] == [["5"], ["7"], ["9"], ["14"], ["16"], ["Schedule II"]]
    assert by_ref["Amendment item 8"].amends_rules == [] and by_ref["Amendment item 8"].introduces_schedules == [
        "Schedule II-A", "Schedule II-B", "Schedule II-C"]
    original = parse_document(
        DocumentInfo(doc_id="ewaste_rules_2022", document_name="E-Waste (Management) Rules, 2022", file_name="o.pdf", document_year=2022),
        [PageText(1, "1. Short title. - (1) These rules apply.\n5. Duties of maker. - (1) A maker shall act.\nSCHEDULE - II\nItem A")])
    graph = build_knowledge_graph(original + clauses)
    j = "ewaste_amendment_2023_jul"
    assert node_edges(graph, clause_node(f"{j}::amendment_item_8"), "INTRODUCES", "out") == sorted(
        rule_node(j, s) for s in ("Schedule II-A", "Schedule II-B", "Schedule II-C"))
    assert node_edges(graph, rule_node(j, "Schedule II-A"), "INSERTED_AFTER", "out") == [rule_node("ewaste_rules_2022", "Schedule II")]
    assert [graph.nodes[v]["rule_number"] for u, v, k in graph.edges(keys=True)
            if k == "AMENDS" and graph.nodes[u]["label"] == "Amendment item 7"] == ["Schedule II"]
    assert not any(k == "AMENDS" and graph.nodes[v].get("inserted_by_amendment") for _, v, k in graph.edges(keys=True))
