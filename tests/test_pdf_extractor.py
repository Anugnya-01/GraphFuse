"""Tests for PDF extraction, text cleaning and metadata detection."""
import json

import pytest

from src.ingestion.pdf_extractor import (
    PDFExtractionError, PageText, build_document_info, detect_date, extract_pages,
    load_manifest, make_doc_id,
)
from src.ingestion.text_cleaner import clean_page_text, clean_pages, remove_repeated_lines
from tests.conftest import (
    AMENDMENT_FILE, AMENDMENT_PAGES, ORIGINAL_FILE, ORIGINAL_PAGES, write_pdf,
)


def test_extract_pages_keeps_page_numbers(tmp_path):
    pdf = write_pdf(tmp_path / ORIGINAL_FILE, ORIGINAL_PAGES)
    pages = extract_pages(pdf)
    assert [p.page_number for p in pages] == [1, 2, 3]
    assert "Duties of producer" in pages[1].text


def test_missing_file_raises(tmp_path):
    with pytest.raises(PDFExtractionError, match="not found"):
        extract_pages(tmp_path / "nope.pdf")


def test_non_pdf_extension_raises(tmp_path):
    (tmp_path / "notes.txt").write_text("hello")
    with pytest.raises(PDFExtractionError, match="Not a PDF"):
        extract_pages(tmp_path / "notes.txt")


def test_corrupt_pdf_raises(tmp_path):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"this is not a pdf at all")
    with pytest.raises(PDFExtractionError):
        extract_pages(bad)


def test_pdf_without_text_raises(tmp_path):
    blank = write_pdf(tmp_path / "blank.pdf", [[]])
    with pytest.raises(PDFExtractionError, match="no extractable text"):
        extract_pages(blank)


def test_clean_page_text_removes_page_numbers_but_keeps_markers():
    raw = "Page 3\n(1) Every producer shall  comply.\n12\n(a) first item;\n"
    cleaned = clean_page_text(raw)
    assert "Page 3" not in cleaned.split("\n")
    assert "12" not in cleaned.split("\n")
    assert "(1) Every producer shall comply." in cleaned
    assert "(a) first item;" in cleaned


def test_clean_page_text_rejoins_split_words_but_keeps_compounds():
    cleaned = clean_page_text("waste recy-\ncling and sub-\nrule (1)")
    assert "recycling" in cleaned
    assert "sub-rule" in cleaned


def test_remove_repeated_lines_only_in_edge_zones():
    # Pages are long enough that the "body line" rows sit outside the 3-line header/footer zones.
    pages = [f"RUNNING HEADER {i}\n" + "\n".join(f"body line {j} on page {i}" for j in range(10))
             + f"\nlast {i}" for i in range(4)]
    cleaned = remove_repeated_lines(pages)
    assert all("RUNNING HEADER" not in page for page in cleaned)
    assert all("body line 5 on page" in page for page in cleaned)


def test_clean_pages_drops_fixture_header(tmp_path):
    pages = extract_pages(write_pdf(tmp_path / ORIGINAL_FILE, ORIGINAL_PAGES))
    cleaned = clean_pages(pages)
    assert all("TEST FIXTURE HEADER" not in p.text for p in cleaned)
    assert [p.page_number for p in cleaned] == [1, 2, 3]


def test_document_info_detects_title_date_year(tmp_path):
    pages = clean_pages(extract_pages(write_pdf(tmp_path / ORIGINAL_FILE, ORIGINAL_PAGES)))
    info = build_document_info(tmp_path / ORIGINAL_FILE, pages)
    assert info.document_name == "Test Fixture Rules, 2099"
    assert info.document_date == "2099-01-01"
    assert info.document_year == 2099
    assert info.is_amendment is False
    assert info.doc_id == "test_fixture_rules_2099"


def test_amendment_detected_from_name(tmp_path):
    pages = clean_pages(extract_pages(write_pdf(tmp_path / AMENDMENT_FILE, AMENDMENT_PAGES)))
    info = build_document_info(tmp_path / AMENDMENT_FILE, pages)
    assert info.is_amendment is True
    assert info.document_year == 2100


def test_manifest_overrides_detection(tmp_path):
    pages = [PageText(1, "Some text without any title or date")]
    info = build_document_info(tmp_path / "x.pdf", pages, {
        "document_name": "Custom Name", "document_year": 2023, "is_amendment": True,
        "amends_document_ids": ["base_doc"],
    })
    assert (info.document_name, info.document_year, info.is_amendment) == ("Custom Name", 2023, True)
    assert info.amends_document_ids == ["base_doc"]


def test_detect_date_returns_none_when_absent():
    assert detect_date([PageText(1, "no dates here")]) is None


def test_manifest_loading(tmp_path):
    assert load_manifest(tmp_path / "missing.json") == {}
    good = tmp_path / "m.json"
    good.write_text(json.dumps({"A.PDF": {"document_year": 2022}, "_note": "ignored"}))
    assert load_manifest(good) == {"a.pdf": {"document_year": 2022}}
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(PDFExtractionError):
        load_manifest(bad)


def test_make_doc_id():
    assert make_doc_id("E-Waste Rules (2022).pdf") == "e_waste_rules_2022"


# ---- bilingual Gazette PDFs (formats seen in official PDFs; the wording below is invented) ----
from src.ingestion.text_cleaner import is_boilerplate_line, is_hindi_line
from src.ingestion.pdf_extractor import detect_date, detect_title

HINDI = "यह परीक्षण के लिए बनाया गया हिंदी पाठ है"


def test_hindi_lines_are_detected_and_english_lines_are_not():
    assert is_hindi_line(HINDI)
    assert is_hindi_line("(7) " + HINDI)             # numbering marker + Hindi text
    assert not is_hindi_line("(7) The Board may order that the test be repeated.")
    assert not is_hindi_line("QEPR = Qp x Cf")


def test_cleaner_drops_hindi_and_gazette_furniture_but_keeps_rule_text():
    raw = "\n".join([
        "22  THE GAZETTE OF INDIA : EXTRAORDINARY    [PART II—SEC. 3(i)]",
        "(3) " + HINDI,
        "(3) The Board shall publish a list.",
        "[भाग II—खण् ड 3(i)] " + HINDI + " 23",
        "[F. No. 12/136/2021-TEST]",
        "A. NAME, Addl. Secy.",
        "Note. - The principal rules were published in the Gazette of India, Extraordinary,",
        "vide number G.S.R. 1(E), dated the 1st January, 2099.",
        "Uploaded by Dte. of Printing at Test Press",
    ])
    assert clean_page_text(raw) == "(3) The Board shall publish a list."


def test_boilerplate_detection():
    assert is_boilerplate_line("12 THE GAZETTE OF INDIA : EXTRAORDINARY [PART II—SEC. 3(i)]")
    assert is_boilerplate_line("PUBLISHED BY AUTHORITY")
    assert not is_boilerplate_line("3. Definitions. - (1) In these rules, unless the context otherwise requires, -")


def test_title_comes_from_the_short_title_sentence_even_when_wrapped():
    pages = [PageText(1, "G.S.R. 1(E).—Whereas the draft rules, namely the Test Rules, 2099 were published\n"
                         "1. Short title. - (1) These rules may be called the Test (Management) Rules,\n2099.")]
    assert detect_title(pages) == "Test (Management) Rules, 2099"


def test_date_prefers_the_notification_date_over_other_dates():
    pages = [PageText(1, "dated the 19th May, 2098 draft\nNew Delhi, the 2nd November 2099\n"
                         "Note: principal rules dated the 5th June, 2090")]
    assert detect_date(pages) == "2099-11-02"


def test_english_text_found_after_a_long_hindi_half(tmp_path):
    hindi_pages = [PageText(i, "") for i in range(1, 21)]       # Hindi pages become empty after cleaning
    english = PageText(21, "New Delhi, the 2nd November 2099\n1. Short title. - (1) These rules may be called "
                           "the Test Rules, 2099.")
    info = build_document_info(tmp_path / "x.pdf", hindi_pages + [english])
    assert info.document_name == "Test Rules, 2099" and info.document_year == 2099
