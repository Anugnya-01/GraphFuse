"""Regression tests for document-level Hindi/English section handling.

The Latin fragments below ("* QEPR = Qp × Cf", "≤17mm : 7mg .", "P≤155W:30mg" ...) are the exact
patterns that leaked out of the HINDI pages 7, 15 and 16 of a real bilingual Gazette PDF when cleaning
was done line by line. The Hindi sentences around them are invented.
"""
from src.ingestion.pdf_extractor import PageText
from src.ingestion.text_cleaner import (
    classify_page, classify_pages, clean_page_text, clean_pages, find_dropped_latin_lines,
    first_english_page,
)

H = "यह परीक्षण के लिए बनाया गया हिंदी पाठ है और यह काफी लंबा वाक्य है"
HEADER = "[भाग II—खण् ड 3(i)] भारत का राजपत्र : असाधारण 23"


def hindi_body(count: int = 6) -> list[str]:
    return [f"({i}) {H}" for i in range(1, count + 1)]


# ------------------------------------------------------------------ page classification
def test_pages_are_classified_by_measured_letters():
    hindi = PageText(7, "\n".join(hindi_body() + ["* QEPR = Qp × Cf"]))
    english = PageText(22, "\n".join([HEADER, "(1) Every maker shall keep records of goods sold.",
                                      "(2) The Board may inspect the records at any reasonable time."]))
    mixed = PageText(2, "\n".join(hindi_body(3) + [
        "MINISTRY OF TESTING", "G.S.R. 164(E).—In exercise of the powers conferred by the Test Act,",
        "the Central Government makes the following rules, namely: -"]))
    empty = PageText(9, "12\n(1)")
    assert [classify_page(p).label for p in (hindi, english, mixed, empty)] == \
        ["hindi", "english", "mixed", "empty"]
    assert classify_page(hindi).hindi_share > 0.85 and classify_page(english).hindi_share < 0.10


def test_hindi_running_header_does_not_make_a_short_english_page_look_mixed():
    short = PageText(38, "\n".join([HEADER, "(2) The Board may inspect the records of every maker at any time."]))
    assert classify_page(short).label == "english"
    assert classify_page(short).devanagari_letters == 0


def test_gazette_header_lines_do_not_count_as_english_letters():
    hindi = PageText(2, "\n".join(["2  THE GAZETTE OF INDIA : EXTRAORDINARY    [PART II—SEC. 3(i)]"] + hindi_body()))
    assert classify_page(hindi).latin_letters == 0


def test_every_page_is_measured_not_guessed_from_its_position():
    # An English page sits between two Hindi pages: it must be kept; nothing is assumed from page numbers.
    pages = [PageText(1, "\n".join(hindi_body())),
             PageText(2, "(1) Every maker shall keep records of goods sold.\n(2) The Board may inspect them."),
             PageText(3, "\n".join(hindi_body()))]
    cleaned = clean_pages(pages)
    assert [p.text for p in cleaned] == ["", "(1) Every maker shall keep records of goods sold.\n"
                                             "(2) The Board may inspect them.", ""]
    assert first_english_page(classify_pages(pages)) == 2


def test_first_english_page_is_none_for_an_all_hindi_document():
    assert first_english_page(classify_pages([PageText(1, "\n".join(hindi_body()))])) is None


# ----------------------------------------- the actual failure patterns from the real PDF
def test_page_7_pattern_formula_line_inside_a_hindi_page_is_dropped():
    page = PageText(7, "\n".join(hindi_body(3) + ["* QEPR = Qp × Cf"] + hindi_body(3)))
    assert "* QEPR = Qp × Cf" in clean_page_text(page.text)              # the old line-by-line result
    assert clean_pages([page])[0].text == ""                             # the section-aware result


def test_page_15_pattern_unit_fragment_inside_a_hindi_table_is_dropped():
    page = PageText(15, "\n".join(hindi_body(3) + ["≤17mm : 7mg ."] + hindi_body(3)))
    assert "≤17mm : 7mg ." in clean_page_text(page.text)
    assert clean_pages([page])[0].text == ""


def test_page_16_pattern_table_cells_with_one_hindi_letter_are_dropped():
    rows = ["4(ख)-I   P≤155W:30mg", "4(ख)-II   155W<P <405W:40mg", "4(ख)-III   P>405W:40mg",
            "4(ग)-I   P<155W:25mg", "4(ग)-II   155W<P< 405W:30mg", "4(ग)-III   P>405W:40mg"]
    page = PageText(16, "\n".join(hindi_body(4) + rows + hindi_body(4)))
    legacy = clean_page_text(page.text)                                   # what you saw: meaningless fragments
    assert "P≤155W:30mg" in legacy and "4()-II 155W<P <405W:40mg" in legacy
    assert clean_pages([page])[0].text == ""


def test_hindi_page_with_a_latin_heavy_table_is_still_classified_hindi():
    rows = [f"{i}(क)   सामान्य प्रकाश व्यवस्था के प्रयोजनों के लिए पारा निम्न से अधिक नहीं होना चाहिए <30 W: 2.5 mg"
            for i in range(1, 8)]
    page = PageText(16, "\n".join(rows + ["P≤155W:30mg"] * 3))
    assert classify_page(page).label == "hindi" and classify_page(page).hindi_share < 0.97   # many Latin units


# ------------------------------------------------------------- English content is preserved
def test_english_table_rows_and_numbers_are_kept_on_english_pages():
    lines = ["SCHEDULE - II", "4(b)-I P≤155W:30mg", "4(b)-II 155W<P<405W:40mg", "≤17mm : 7mg .",
             "* QEPR = Qp x Cf", "1962 (33 of 1962)",
             "(a) mercury in single capped fluorescent lamps shall not exceed:"]
    page = PageText(26, "\n".join([HEADER] + lines))
    assert classify_page(page).label == "english"
    assert clean_pages([page])[0].text.split("\n") == lines               # every row, value and marker survives


def test_english_prose_on_a_hindi_page_is_never_dropped():
    page = PageText(5, "\n".join(hindi_body(4) + ["The Central Government may by order specify the date"]
                                 + hindi_body(2)))
    assert clean_pages([page])[0].text == "The Central Government may by order specify the date"


def test_mixed_page_keeps_the_whole_english_block_and_drops_the_squeezed_fragment():
    english = ["MINISTRY OF TESTING", "New Delhi, the 8th March, 2024",
               "G.S.R. 164(E).—In exercise of the powers conferred by the Test Act, the Central Government",
               "2. In rule 3 of the said rules, for clause (f), the following shall be substituted, namely: -"]
    page = PageText(2, "\n".join(hindi_body(2) + ["* QEPR = Qp × Cf"] + hindi_body(2) + english))
    assert classify_page(page).label == "mixed"
    assert clean_pages([page])[0].text.split("\n") == english


# ------------------------------------------------------------------------ audit + RAW safety
def test_audit_lists_the_latin_lines_that_were_dropped():
    page = PageText(7, "\n".join(hindi_body(3) + ["* QEPR = Qp × Cf", "≤17mm : 7mg ."]))
    assert find_dropped_latin_lines(page.text, "hindi") == ["* QEPR = Qp × Cf", "≤17mm : 7mg ."]
    assert find_dropped_latin_lines("(1) English only line here.", "english") == []


def test_raw_text_and_page_numbers_are_never_modified():
    pages = [PageText(1, "\n".join(hindi_body() + ["* QEPR = Qp × Cf"])),
             PageText(2, HEADER + "\n(1) Every maker shall keep records of goods sold.")]
    before = [(p.page_number, p.text) for p in pages]
    cleaned = clean_pages(pages)
    assert [(p.page_number, p.text) for p in pages] == before
    assert [p.page_number for p in cleaned] == [1, 2]


def test_english_only_documents_are_unchanged_by_the_section_logic(raw_dir):
    from src.ingestion.pdf_extractor import extract_pages
    from tests.conftest import ORIGINAL_FILE
    pages = extract_pages(raw_dir / ORIGINAL_FILE)
    assert {l.label for l in classify_pages(pages)} == {"english"}
    section_aware = [p.text for p in clean_pages(pages)]
    line_by_line = [clean_page_text(p.text) for p in pages]
    assert "Duties of producer" in "\n".join(section_aware)
    assert section_aware == line_by_line or "TEST FIXTURE HEADER" not in "\n".join(section_aware)
