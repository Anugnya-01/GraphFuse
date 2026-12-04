"""Regression tests for Schedule I-V chunking (logical units instead of arbitrary length cuts).

The real fixtures reproduce two problems seen in clauses_review.csv: a sentence of Schedule I (vi)
cut in half, and the heading of Schedule V row 5 separated from its duties.
"""
from src.ingestion.clause_parser import (
    _chunk_lines, _chunk_schedule_lines, _join, _schedule_units, parse_document,
)
from src.ingestion.pdf_extractor import PageText
from src.schemas import DocumentInfo
from tests.real_schedule_lines import SCHEDULE_I_LINES, SCHEDULE_V_LINES

SENTENCE = "features having the potential of sex selection and their accessories"
HEAD_5 = "5. Responsibilities of Bureau of Indian Standards/ Ministry of Electronics and Information Technology"
DUTIES_5 = "To issue standards for refurbished products."


def texts(chunks):
    return [text for text, _ in chunks]


def holding(chunks, needle):
    return [text for text in texts(chunks) if needle in text]


# ------------------------------------------------------------- the two reported problems (real lines)
def test_schedule_i_sentence_is_not_split_between_chunks():
    old = texts(_chunk_lines(SCHEDULE_I_LINES, 1200))
    assert not any(SENTENCE in chunk for chunk in old)                # the old behaviour cut it in half
    new = holding(_chunk_schedule_lines(SCHEDULE_I_LINES, 1200), SENTENCE)
    assert len(new) == 1
    assert new[0].startswith("(vi) Medical Devices")                  # the whole category travels together


def test_schedule_v_heading_stays_with_its_duties():
    old = texts(_chunk_lines(SCHEDULE_V_LINES, 1200))
    assert not any(HEAD_5 in chunk and DUTIES_5 in chunk for chunk in old)
    new = holding(_chunk_schedule_lines(SCHEDULE_V_LINES, 1200), HEAD_5)
    assert len(new) == 1 and DUTIES_5 in new[0]
    assert new[0].index(HEAD_5) < new[0].index(DUTIES_5)


def test_every_schedule_v_row_head_is_in_the_same_chunk_as_its_first_duty():
    chunks = texts(_chunk_schedule_lines(SCHEDULE_V_LINES, 1200))
    for head, first_duty in (("3. Responsibilities of Local Bodies (Urban and Rural).", "(1) To ensure that e-waste"),
                             ("4. Responsibilities of Port authority", "(1) Verify the import")):
        assert any(head in chunk and first_duty in chunk for chunk in chunks), head


# ------------------------------------------------------- nothing lost, nothing duplicated, order kept
def test_chunks_joined_equal_the_original_schedule_text_exactly():
    for lines in (SCHEDULE_I_LINES, SCHEDULE_V_LINES):
        for max_chars in (300, 800, 1200, 2500):
            chunks = texts(_chunk_schedule_lines(lines, max_chars))
            assert " ".join(chunks) == _join(lines), max_chars       # no loss, no duplication, same order
            assert all(chunk.strip() for chunk in chunks)


def test_first_line_indexes_are_increasing_and_valid():
    indexes = [index for _, index in _chunk_schedule_lines(SCHEDULE_V_LINES, 1200)]
    assert indexes == sorted(indexes) and indexes[0] == 0 and indexes[-1] < len(SCHEDULE_V_LINES)


# ---------------------------------------------------------------- sizing rules
def test_an_entry_slightly_over_the_limit_is_kept_whole():
    entry = ["1. Heading of a long entry"] + [f"Line {i} of the entry with some more words in it to add length." for i in range(1, 23)]
    other = ["2. Another entry that is short."]
    assert 1200 < len(_join(entry)) <= 1800
    chunks = texts(_chunk_schedule_lines(entry + other, 1200))
    assert chunks == [_join(entry), _join(other)]


def test_a_much_larger_entry_is_cut_at_sentence_ends_only():
    lines = ["1. Big entry:"] + [f"Sentence number {i} of the big entry which has quite a few words." for i in range(1, 80)]
    chunks = texts(_chunk_schedule_lines(lines, 1200))
    assert len(chunks) > 2 and " ".join(chunks) == _join(lines)
    assert all(chunk.endswith(".") for chunk in chunks)               # never cut mid-sentence


def test_a_lead_in_colon_is_never_the_cut_point():
    lines = ["1. Entry:"] + [f"Filler sentence {i} that makes the entry quite long indeed." for i in range(1, 22)]
    lines += ["Mercury in lamps not exceeding (per burner):"] + [f"(c)-{i} P<155 W:25mg" for i in range(1, 30)]
    chunks = texts(_chunk_schedule_lines(lines, 1200))
    assert not any(chunk.endswith(":") for chunk in chunks)
    assert " ".join(chunks) == _join(lines)


def test_table_rows_are_cut_after_a_row_code():
    lines = ["(i) Information technology equipment:"] + [f"Device name number {i} ITEW{i}" for i in range(1, 160)]
    chunks = texts(_chunk_schedule_lines(lines, 1200))
    assert len(chunks) > 2 and " ".join(chunks) == _join(lines)
    assert all(chunk.split()[-1].startswith("ITEW") for chunk in chunks)


def test_text_without_any_clean_boundary_still_splits_at_the_limit():
    lines = [f"Row {i} of the test table with some filler words" for i in range(60)]
    chunks = texts(_chunk_schedule_lines(lines, 300))
    assert len(chunks) > 3 and " ".join(chunks) == _join(lines)
    assert all(len(chunk) <= 300 for chunk in chunks)


# ---------------------------------------------------------------- entry detection
def test_entries_are_numbered_roman_or_number_dot_letter_but_not_plain_lettered_items():
    lines = ["[See rule 3]", "Sl. No.", "4.(a) Mercury in lamps: 15mg", "(b) Mercury in sodium lamps", "5. Lead in glass",
             "(a) lettered item stays with its entry", "(vi) Medical devices"]
    units = _schedule_units(lines)
    assert len(units) == 3
    assert units[0][:2] == ["[See rule 3]", "Sl. No."] and units[0][2] == "4.(a) Mercury in lamps: 15mg"   # heading joins first entry
    assert units[1][0] == "5. Lead in glass" and units[1][-1] == "(a) lettered item stays with its entry"
    assert units[2] == ["(vi) Medical devices"]


# ------------------------------------------------------------- through parse_document
def _info():
    return DocumentInfo(doc_id="d", document_name="Test Rules, 2099", file_name="d.pdf", document_year=2099)


def test_parse_document_keeps_refs_ids_pages_and_text_for_schedules():
    page = PageText(38, "1. Short title. - (1) These rules apply.\nSCHEDULE - V\n" + "\n".join(SCHEDULE_V_LINES))
    first = parse_document(_info(), [page])
    again = parse_document(_info(), [page])
    schedule = [c for c in first if c.rule_number == "Schedule V"]
    assert [c.clause_id for c in first] == [c.clause_id for c in again]                       # deterministic ids
    assert [c.clause_ref for c in schedule] == ["Schedule V"] + [f"Schedule V [part {n}]" for n in range(2, len(schedule) + 1)]
    assert [c.clause_id for c in schedule][0] == "d::schedule_v" and len({c.clause_id for c in first}) == len(first)
    assert all(c.page_start == c.page_end == 38 for c in schedule)
    assert " ".join(c.text for c in schedule) == _join(SCHEDULE_V_LINES)


def test_rules_and_preamble_are_not_affected_by_the_schedule_chunker():
    preamble_lines = [f"Preamble sentence {i} that goes on and on for a while." for i in range(40)]
    text = "\n".join(preamble_lines) + "\n1. Short title. - (1) These rules apply.\n(2) They apply at once.\nSCHEDULE - I\nItem A"
    clauses = parse_document(_info(), [PageText(1, text)], max_chars=300)
    pre = [c.text for c in clauses if c.rule_number == "Preamble"]
    assert pre == texts(_chunk_lines(preamble_lines, 300))                                     # old chunker for the preamble
    assert [c.clause_ref for c in clauses if c.rule_number == "1"] == ["Rule 1(1)", "Rule 1(2)"]
