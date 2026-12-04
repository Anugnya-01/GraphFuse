"""Regression tests for table reading order, notification footer and English-counterpart audit.

They use short excerpts of the RAW text of the real E-Waste (Management) Rules, 2022 PDF
(see tests/real_gazette_excerpts.py), because the exact column spacing is what the code reads.
"""
import re
from collections import Counter

from src.ingestion.pdf_extractor import PageText
from src.ingestion.text_cleaner import (
    clean_page_text, extract_notification_footer, find_english_counterpart,
    repair_table_reading_order,
)
from tests.real_gazette_excerpts import P26, P33, P34, P36, P37, P38


def join(lines):
    return "\n".join(lines)


def norm(text):
    """Non-empty lines with whitespace collapsed."""
    return [re.sub(r"\s+", " ", line).strip() for line in text.split("\n") if line.strip()]


HEAD_3 = "3. Responsibilities of Local Bodies (Urban and Rural)."
HEAD_4 = ("4. Responsibilities of Port authority under Indian Ports Act, 1908 (15 of 1908) and "
          "Customs Authority under the Customs Act, 1962 (52 of 1962).")
HEAD_5 = "5. Responsibilities of Bureau of Indian Standards/ Ministry of Electronics and Information Technology"


# ------------------------------------------------------------- page 38: Schedule V rows 3-5
def test_page_38_left_cells_are_complete_and_in_reading_order():
    out = norm(repair_table_reading_order(join(P38)))
    assert HEAD_3 in out and HEAD_4 in out and HEAD_5 in out


def test_page_38_duty_sentences_are_not_mixed_with_cell_text():
    out = norm(repair_table_reading_order(join(P38)))
    i = out.index("(1) To ensure that e-waste if found to be mixed with Municipal Solid Waste is")
    assert out[i + 1:i + 3] == ["properly segregated, collected and is channelised to registered recycler or",
                                "refurbisher."]
    j = out.index("To issue standards for refurbished products. Bureau of Indian Standards/ Ministry of")
    assert out[j + 1:j + 3] == ["Electronics and Information Technology shall also develop guidelines for",
                                "refurbishers with respect to Compulsory Registration Scheme."]
    # "Responsibilities" (the cell title) now appears only in the three row heads, never inside duty text
    assert [line for line in out if "Responsibilities" in line] == [HEAD_3, HEAD_4, HEAD_5]


def test_page_38_text_of_row_4_citations_is_whole():
    cleaned = clean_page_text(join(P38), "english")
    assert "Indian Ports Act, 1908 (15 of 1908) and Customs Authority under the Customs Act, 1962 (52 of 1962)." in cleaned
    assert "the Customs Act, 1962." in cleaned            # the duty (3) citation is untouched


def test_page_38_no_word_is_lost_or_added_by_the_repair():
    before = Counter(join(P38).split())
    after = Counter(repair_table_reading_order(join(P38)).split())
    assert before == after


def test_page_38_rows_before_the_first_row_start_are_left_alone():
    out = norm(repair_table_reading_order(join(P38)))
    assert out[:3] == ["(4) Implementation of programmes to encourage environmentally sound recycling.",
                       "(5) Any other function delegated by the Ministry/ Central Pollution Control Board",
                       "under these rules."]


# ------------------------------------------------------------- page 37: Schedule V rows 1-2
def test_page_37_row_1_authority_name_is_not_split_around_the_first_duty():
    out = norm(repair_table_reading_order(join(P37)))
    i = out.index("1. Central Pollution Control Board")
    assert out[i + 1:i + 3] == ["(1) Operation and maintenance of Extended Producer Responsibility Portal and",
                                "monitoring of Extended Producer Responsibility compliance."]
    assert "2. State Pollution Control Boards or Pollution Control Committees of Union territories" in out


def test_page_37_schedule_iv_rows_on_the_same_page_are_unchanged():
    # Rows whose cells already read correctly must come out exactly as they went in.
    out = norm(repair_table_reading_order(join(P37)))
    assert "1. 2023-2024 15% of the sales figure of financial year 2021-22" in out
    assert "3. 2025-2026 onwards 20% of the sales figure of the financial year two years back" in out


def test_page_37_no_word_is_lost_or_added_by_the_repair():
    assert Counter(join(P37).split()) == Counter(repair_table_reading_order(join(P37)).split())


# ------------------------------------- page 36: text that looks like a table but is not (damage guard)
def test_page_36_rows_with_a_wide_gap_in_a_sentence_are_not_rewritten():
    # Row 33 has a 6-space gap inside "on the      basis of"; row 35 has an empty column and a stray "2".
    # An earlier version reordered both ("...diodes on the body / basis of a zinc borate glass").
    assert repair_table_reading_order(join(P36)) == join(P36)
    cleaned = clean_page_text(join(P36), "english")
    assert "33. Lead in the plating layer of high voltage diodes on the basis of a zinc borate glass\nbody" in cleaned
    assert "35. 2 Cadmium in color converting II-VI LED" in cleaned


def test_a_single_candidate_row_is_never_rewritten():
    start = next(i for i, line in enumerate(P38) if line.lstrip().startswith("3."))
    stop = next(i for i, line in enumerate(P38) if line.lstrip().startswith("4."))
    one_row = join(P38[start:stop])
    assert repair_table_reading_order(one_row) == one_row


def test_text_without_any_table_is_returned_unchanged():
    text = "(1) Every maker shall keep records.\n(2) The Board may inspect the records.\n"
    assert repair_table_reading_order(text) == text


# ------------------------------------------------ page 38: notification footer (file number, signatory)
def test_footer_is_extracted_from_the_real_page_38_but_kept_out_of_clause_text():
    footer = extract_notification_footer([PageText(38, join(P38))])
    assert footer.file_number == "12/136/2021-HSMD"
    assert footer.designation == "Addl. Secy." and footer.signatory
    assert footer.page_number == 38
    cleaned = clean_page_text(join(P38), "english")
    assert "F. No." not in cleaned and "Secy" not in cleaned


def test_footer_extraction_with_invented_values_and_edge_cases():
    page = PageText(9, "text\n   [F. No. 12/345/2099-TEST]\n\n   A. SAMPLE NAME, Joint Secretary\nmore")
    footer = extract_notification_footer([PageText(1, "[F. No. 1/1/1999-OLD]"), page])
    assert (footer.file_number, footer.signatory, footer.designation, footer.page_number) == \
        ("12/345/2099-TEST", "A. SAMPLE NAME", "Joint Secretary", 9)        # the last footer wins
    assert extract_notification_footer([PageText(1, "no footer here\n(1) text")]) is None
    assert extract_notification_footer([PageText(1, "[फा. सं. 12/136/2021-एचएसएमडी]")]) is None   # Hindi form ignored
    only_number = extract_notification_footer([PageText(1, "[F. No. 7/7/2099-X]\n(1) next text")])
    assert only_number.file_number == "7/7/2099-X" and only_number.signatory is None


# --------------------------------- dropped Hindi-page values vs their English counterparts (audit)
def test_english_counterparts_of_the_dropped_fragments_exist_and_are_found():
    p26, p33, p34 = PageText(26, join(P26)), PageText(33, join(P33)), PageText(34, join(P34))
    assert find_english_counterpart("* QEPR = Qp × Cf", [p26])[0] == 26                       # page 7 fragment
    page, window = find_english_counterpart("≤17mm : 7mg .", [p33])                          # page 15 fragment
    assert page == 33 and "tubediameter ≤17 mm : 7mg" in window                              # value wrapped over 2 lines
    expected = {"4(ख)-I P≤155W:30mg": "(b)-I P ≤155 W : 30 mg",                              # page 16 fragments
                "4(ख)-II 155W<P <405W:40mg": "(b)-II 155 W < P <405 W : 40 mg",
                "4(ग)-I P<155W:25mg": "(c)-I P<155 W:25mg",
                "4(ग)-II 155W<P< 405W:30mg": "(c)-II 155 W < P < 405 W:30 mg"}
    for dropped, english in expected.items():
        found = find_english_counterpart(dropped, [p34])
        assert found and english in found[1], dropped


def test_no_counterpart_is_claimed_when_the_values_differ_or_info_is_too_thin():
    p34 = PageText(34, join(P34))
    assert find_english_counterpart("P≤155W:99mg", [p34]) is None       # different limit
    assert find_english_counterpart("1962 (1962", [p34]) is None        # two tokens: cannot tell citations apart


def test_the_english_counterparts_themselves_survive_cleaning():
    cleaned = norm(clean_page_text(join(P34), "english"))
    assert "(b)-I P ≤155 W : 30 mg" in cleaned and "(c)-III P >405 W:40 mg" in cleaned
    assert "mm : 7mg" in norm(clean_page_text(join(P33), "english"))
    assert "*QEPR = Qp x Cf" in norm(clean_page_text(join(P26), "english"))


# ------------------------------------------------ footer must appear in the inspect_pdf.py report file
def test_inspect_report_has_a_separate_footer_section_from_the_real_page_38_lines():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "inspect_pdf_script", Path(__file__).resolve().parent.parent / "scripts" / "inspect_pdf.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    section = script.footer_report_lines(extract_notification_footer([PageText(38, join(P38))]))
    text = "\n".join(section)
    assert "NOTIFICATION FOOTER" in section[0]
    assert "File number : 12/136/2021-HSMD" in text and "Designation : Addl. Secy." in text
    assert "PDF page    : 38" in text and "Signatory   : not found" not in text
    assert "No '[F. No." in "\n".join(script.footer_report_lines(None))      # absent footer is stated, not hidden
