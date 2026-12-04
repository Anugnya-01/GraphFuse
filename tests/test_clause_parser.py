"""Tests for rule / sub-rule / clause parsing and amendment parsing."""
from src.ingestion.clause_parser import (
    find_rule_numbers, find_schedule_refs, parse_document,
)
from src.ingestion.pdf_extractor import PageText
from src.schemas import DocumentInfo
from tests.conftest import AMENDMENT_DOC_ID, ORIGINAL_DOC_ID


def by_ref(clauses, doc_id):
    return {c.clause_ref: c for c in clauses if c.doc_id == doc_id}


def test_original_rules_are_split_into_expected_references(clauses):
    refs = set(by_ref(clauses, ORIGINAL_DOC_ID))
    assert refs == {
        "Preamble", "Rule 1(1)", "Rule 1(2)",
        "Rule 2(1)(a)", "Rule 2(1)(b)", "Rule 2(1)(c)",
        "Rule 3(1)", "Rule 3(2)", "Rule 4", "Rule 5", "Schedule I",
    }


def test_clause_metadata_is_preserved(clauses):
    clause = by_ref(clauses, ORIGINAL_DOC_ID)["Rule 3(1)"]
    assert clause.rule_number == "3" and clause.sub_rule == "1"
    assert clause.rule_heading == "Duties of producer"
    assert clause.document_name == "Test Fixture Rules, 2099"
    assert clause.document_year == 2099 and clause.document_date == "2099-01-01"
    assert clause.is_amendment is False
    # The sentence continues on the next line, which must be joined.
    assert "obtain an EPR Certificate before sale." in clause.text


def test_page_numbers_follow_the_pdf(clauses):
    refs = by_ref(clauses, ORIGINAL_DOC_ID)
    assert refs["Rule 1(1)"].page_start == 1
    assert refs["Rule 2(1)(c)"].page_start == 2   # clause (c) sits at the top of page 2
    assert refs["Rule 5"].page_start == 3


def test_lead_in_text_is_repeated_for_lettered_clauses(clauses):
    clause = by_ref(clauses, ORIGINAL_DOC_ID)["Rule 2(1)(a)"]
    assert clause.text.startswith("In these rules, unless the context otherwise requires")
    assert '"CPCB" means the Central Pollution Control Board' in clause.text


def test_clause_ids_are_unique(clauses):
    ids = [c.clause_id for c in clauses]
    assert len(ids) == len(set(ids))


def test_amendment_items_record_amended_rules(clauses):
    refs = by_ref(clauses, AMENDMENT_DOC_ID)
    assert set(refs) == {"Preamble", "Amendment item 1", "Amendment item 2", "Amendment item 3"}
    assert refs["Amendment item 2"].amends_rules == ["3"]
    # "rule 5" is mentioned only inside the quoted new text, so it is not a target of the amendment.
    assert refs["Amendment item 3"].amends_rules == ["4"]
    assert refs["Amendment item 1"].amends_rules == []
    assert all(c.is_amendment for c in refs.values())
    # The manifest said which document is amended.
    assert refs["Amendment item 2"].amends_document_ids == [ORIGINAL_DOC_ID]
    assert refs["Amendment item 2"].document_year == 2100


def _info(is_amendment=False):
    return DocumentInfo(doc_id="d", document_name="Doc", file_name="d.pdf",
                        document_year=2099, is_amendment=is_amendment)


def test_em_dash_headings_are_parsed():
    pages = [PageText(1, "1. Short title.—(1) These rules apply.\n"
                         "2. Duties.—(1) A producer shall act.\n(2) A recycler shall act.")]
    refs = {c.clause_ref: c for c in parse_document(_info(), pages)}
    assert set(refs) == {"Rule 1(1)", "Rule 2(1)", "Rule 2(2)"}
    assert refs["Rule 2(1)"].rule_heading == "Duties"


def test_roman_numeral_items_stay_inside_their_clause():
    pages = [PageText(1, "1. Duties.—(1) The producer shall,—\n(a) do first thing:\n"
                         "(i) one;\n(ii) two;\n(b) do second thing.")]
    refs = {c.clause_ref: c for c in parse_document(_info(), pages)}
    assert set(refs) == {"Rule 1(1)(a)", "Rule 1(1)(b)"}
    assert "(i) one; (ii) two;" in refs["Rule 1(1)(a)"].text


def test_wrapped_reference_line_is_not_mistaken_for_a_new_clause():
    pages = [PageText(1, "1. Duties.—(1) Items,—\n(a) first, as in clause\n"
                         "(c) of sub-rule (3);\n(b) second.")]
    refs = {c.clause_ref: c for c in parse_document(_info(), pages)}
    # "(c)" cannot follow "(a)", so it is a wrapped line of clause (a), not a new clause.
    assert set(refs) == {"Rule 1(1)(a)", "Rule 1(1)(b)"}
    assert "(c) of sub-rule (3);" in refs["Rule 1(1)(a)"].text


def test_long_schedule_is_chunked():
    lines = "\n".join(f"Row {i} of the test table with some filler words" for i in range(60))
    pages = [PageText(1, "1. Definitions.—(1) Test.\nSCHEDULE II\n" + lines)]
    clauses = parse_document(_info(), pages, max_chars=300)
    schedule_refs = [c.clause_ref for c in clauses if c.clause_ref.startswith("Schedule")]
    assert schedule_refs[0] == "Schedule II"
    assert len(schedule_refs) > 3 and schedule_refs[1] == "Schedule II [part 2]"


def test_find_rule_numbers_variants():
    text = "subject to rule 4, rules 5 and 6A and rules 8 to 10, see sub-rule (2) of rule 3. Rules, 2022"
    assert find_rule_numbers(text) == ["4", "5", "6A", "8", "9", "10", "3"]
    assert find_rule_numbers("These Rules, 2022 apply") == []


def test_find_schedule_refs():
    assert find_schedule_refs("see Schedule I and schedule II") == ["Schedule I", "Schedule II"]


def test_ingestion_report_has_no_errors(ingestion_report):
    assert not ingestion_report.errors
    assert {d.doc_id for d in ingestion_report.documents} == {ORIGINAL_DOC_ID, AMENDMENT_DOC_ID}
    assert all(d.num_clauses > 0 for d in ingestion_report.documents)


# ---- layouts seen in real bilingual Gazette PDFs (invented wording, real formatting) ----
from src.ingestion.clause_parser import find_rule_number_gaps


def _parse(text, is_amendment=False):
    return {c.clause_ref: c for c in parse_document(_info(is_amendment), [PageText(1, text)])}


def test_heading_followed_directly_by_a_numbered_sub_rule():
    refs = _parse("1. Short title. - (1) These rules apply.\n"
                  "2. Definitions. (1) In these rules, unless the context otherwise requires, -\n"
                  "(a) 'board' means the Test Board;\n(b) 'maker' means a person who makes widgets;\n"
                  "(2) Other words have the meaning in the Act.")
    assert set(refs) == {"Rule 1(1)", "Rule 2(1)(a)", "Rule 2(1)(b)", "Rule 2(2)"}
    assert refs["Rule 2(1)(b)"].rule_heading == "Definitions"


def test_heading_that_wraps_onto_a_second_line():
    refs = _parse("1. Short title. - (1) These rules apply.\n"
                  "2. Reduction in the use of hazardous widgets in the manufacture of small and\n"
                  "large widgets or parts. - (1) Every maker shall ensure safety.\n"
                  "(2) The Board shall sample widgets.")
    assert set(refs) == {"Rule 1(1)", "Rule 2(1)", "Rule 2(2)"}
    assert refs["Rule 2(1)"].rule_heading == "Reduction in the use of hazardous widgets in the manufacture of small and large widgets or parts"
    assert refs["Rule 2(1)"].text == "Every maker shall ensure safety."


def test_chapter_headings_are_not_glued_onto_the_previous_rule():
    refs = _parse("1. Short title. - (1) These rules apply.\nCHAPTER II\nWidget Duties Framework\n"
                  "2. Duties. - (1) Makers shall register.\nCHAPTER III\nRESPONSIBILITIES OF MAKERS AND\nSELLERS\n"
                  "3. Penalty. - Makers who fail shall pay.")
    assert set(refs) == {"Rule 1(1)", "Rule 2(1)", "Rule 3"}
    assert all("CHAPTER" not in c.text and "Framework" not in c.text and "SELLERS" not in c.text
               for c in refs.values())


def test_rule_level_lead_in_is_repeated_on_each_numbered_sub_rule():
    refs = _parse("1. Short title. - (1) These rules apply.\n"
                  "2. Responsibilities of the maker. – All makers shall have to, -\n"
                  "(1) register on the portal;\n(2) keep records.")
    assert set(refs) == {"Rule 1(1)", "Rule 2(1)", "Rule 2(2)"}     # the bare lead-in is not a clause
    assert refs["Rule 2(1)"].text == "All makers shall have to, - register on the portal;"
    assert refs["Rule 2(2)"].text == "All makers shall have to, - keep records."


def test_schedule_headings_with_hyphens_are_recognised():
    refs = _parse("1. Short title. - (1) These rules apply.\nSCHEDULE - I\n[See rules 2]\nItem A\n"
                  "SCHEDULE -II\nItem B\nSCHEDULE - III\nItem C")
    assert {"Schedule I", "Schedule II", "Schedule III"} <= set(refs)
    assert "Item B" in refs["Schedule II"].text


def test_roman_items_after_a_sub_rule_number_stay_in_the_sub_rule():
    refs = _parse("1. Short title. - (1) These rules apply.\n"
                  "2. Money. - (1) The Board shall act.\n(2) (i) The fund is kept apart;\n(ii) The fund is audited.\n"
                  "(3) The Board reports yearly.")
    assert set(refs) == {"Rule 1(1)", "Rule 2(1)", "Rule 2(2)", "Rule 2(3)"}
    assert "(ii) The fund is audited." in refs["Rule 2(2)"].text


def test_amendment_targets_come_from_the_instruction_not_the_quoted_text():
    refs = _parse("Preamble line\n1.   (1) These rules may be called the Test (Amendment) Rules, 2100.\n"
                  "2.   In rule 15 of the said rules, after sub-rule (6), the following sub-rules shall be "
                  "inserted, namely: -\n“(7) The Board may fix a price under rule 22.”.\n"
                  "3.   In Schedule-II to the said rules, the entry 37 shall be omitted.", is_amendment=True)
    assert refs["Amendment item 2"].amends_rules == ["15"]
    assert refs["Amendment item 3"].amends_rules == ["Schedule II"]


def test_rule_number_gaps_are_reported():
    text = "1. Alpha rule. - (1) x.\n2. Beta rule. - (1) y.\n4. Gamma rule. - (1) z."
    gaps = find_rule_number_gaps(parse_document(_info(), [PageText(1, text)]))
    assert gaps and "jumps from 2 to 4" in gaps[0]
    assert find_rule_number_gaps(parse_document(_info(), [PageText(1, "1. A. - (1) x.\n2. B. - (1) y.")])) == []
