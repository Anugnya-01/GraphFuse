"""Tests for Hindi/English handling in text_cleaner.py.

All sentences are INVENTED test text. They copy only the *shapes* seen in bilingual Gazette PDFs:
English lines, Hindi lines, and lines that mix the two scripts.
"""
import pytest

from src.ingestion.pdf_extractor import PageText
from src.ingestion.text_cleaner import (
    clean_page_text, clean_pages, is_hindi_line, is_year_echo_fragment, remove_hindi_tokens,
)

HINDI_SENTENCE = "अपशिष्ट विद्युत और इलेक्ट्रॉनिक उपकरण को पुनर्चक्रण हेतु स्वीकार करना"
HINDI_PHRASE = "केंद्रीय प्रदूषण नियंत्रण बोर्ड"


# ---------------------------------------------------------------- English-only lines
@pytest.mark.parametrize("line", [
    "(2) They shall come into force from the 1st day of April, 2023.",
    "(1) Every producer shall register on the portal;",
    "(a) waste batteries as covered under the Test Rules, 2022;",
    "(iii) offers to sell imported equipment; or",
    "5. Responsibilities of the maker. - All makers shall have to, -",
    "3. Definitions. (1) In these rules, unless the context otherwise requires, -",
    "Atomic Energy Act, 1962 (33 of 1962) and rules made there under.",
    "QEPR = Qp x Cf",
    "(2)",
])
def test_english_only_lines_are_kept_exactly(line):
    assert not is_hindi_line(line)
    assert remove_hindi_tokens(line) == line
    assert clean_page_text(line) == line


# ------------------------------------------------------------------ Hindi-only lines
@pytest.mark.parametrize("line", [
    HINDI_SENTENCE,
    "(क) " + HINDI_SENTENCE,
    "(7) " + HINDI_SENTENCE,                       # Latin rule marker in front of Hindi text
    "(घ) परमाणु ऊर्जा अधिनियम, 1962 (1962 का 33) के अधीन",   # Latin digits inside a Hindi line
    "[भाग II—खण् ड 3(i)] भारत का राजपत्र : असाधारण 23",
    "सीपीसीबी (CPCB) के दिशानिर्देश",                  # Hindi sentence containing one English acronym
    "।",                                           # a lone Devanagari punctuation mark
])
def test_hindi_lines_are_dropped(line):
    assert is_hindi_line(line)
    assert clean_page_text(line) == ""


# ------------------------------------------------------------------ mixed-language lines
def test_english_majority_line_keeps_all_english_words():
    # The old rule (>= 0.2 of characters, matras included) deleted this whole line: English was lost.
    line = ("The Central Pollution Control Board shall lay down guidelines for imposition and "
            "collection of environmental compensation " + HINDI_PHRASE)
    assert not is_hindi_line(line)
    assert clean_page_text(line) == ("The Central Pollution Control Board shall lay down guidelines "
                                     "for imposition and collection of environmental compensation")


def test_short_english_label_next_to_hindi_is_kept():
    assert clean_page_text("Refrigerator फ्रिज CEEW2") == "Refrigerator CEEW2"


def test_rule_markers_survive_in_mixed_lines():
    assert clean_page_text("(2) The Board शब्द shall publish a list.") == "(2) The Board shall publish a list."
    assert clean_page_text("(b) the Steering Committee समिति shall meet;") == "(b) the Steering Committee shall meet;"


def test_hindi_majority_line_with_english_words_is_dropped_whole():
    line = "इस नियम के अंतर्गत CPCB द्वारा जारी दिशानिर्देश और मानक संचालन प्रक्रिया का पालन करना"
    assert is_hindi_line(line)
    assert clean_page_text(line) == ""


def test_short_english_clause_with_a_longer_hindi_tail_is_not_lost():
    # Hindi letters outnumber English letters here, but the English words must survive.
    line = "(b) of goods returned " + HINDI_PHRASE
    assert not is_hindi_line(line)
    assert clean_page_text(line) == "(b) of goods returned"


def test_a_unit_or_acronym_on_a_hindi_line_does_not_save_the_line():
    assert is_hindi_line("1(क) सामान्य प्रकाश व्यवस्था के प्रयोजनों के लिए 3.5 mg")
    assert is_hindi_line("सीपीसीबी (CPCB) के दिशानिर्देश")


def test_stray_devanagari_character_inside_an_english_word_is_repaired():
    assert clean_page_text("The producer shall reg\u0905ister on the portal") == "The producer shall register on the portal"


def test_threshold_uses_letters_not_vowel_marks():
    # One Hindi word full of vowel marks must not tip a long English line over the threshold.
    line = "The Central Government may by order establish one or more platforms केंद्रीय"
    assert not is_hindi_line(line)
    assert clean_page_text(line).endswith("platforms")


# ------------------------------------------------------------ "1962 (1962" style artifacts
def test_year_echo_fragment_is_detected_only_when_it_is_a_bare_fragment():
    assert is_year_echo_fragment("1962 (1962")
    assert is_year_echo_fragment("1986 ( 1986")
    assert not is_year_echo_fragment("Atomic Energy Act, 1962 (33 of 1962) and rules")   # genuine English
    assert not is_year_echo_fragment("(1962")
    assert not is_year_echo_fragment("(2)")
    assert not is_year_echo_fragment("2022.")


def test_year_echo_fragment_is_removed_but_neighbouring_text_is_kept():
    page = "\n".join([
        "(d) radio-active wastes as covered under the Atomic Energy Act,",
        "1962 (1962",
        "(33 of 1962) and rules made there under.",
        "(2) They shall come into force at once.",
    ])
    assert clean_page_text(page).split("\n") == [
        "(d) radio-active wastes as covered under the Atomic Energy Act,",
        "(33 of 1962) and rules made there under.",
        "(2) They shall come into force at once.",
    ]


def test_year_echo_inside_a_line_with_english_words_is_not_deleted():
    # We cannot be sure such a line is junk, so we never delete it automatically.
    line = "the Atomic Energy Act, 1962 (1962 and rules"
    assert clean_page_text(line) == line


# ------------------------------------------------------------------------- a whole page
def test_bilingual_page_keeps_english_lines_in_order_with_their_markers():
    page = "\n".join([
        "[भाग II—खण् ड 3(i)] भारत का राजपत्र : असाधारण 23",
        "(3) " + HINDI_SENTENCE,
        "3. Duties of the maker. - (1) Every maker shall keep records,",
        "(a) " + HINDI_SENTENCE,
        "(a) of goods sold; and",
        "(b) of goods returned " + HINDI_PHRASE,
        "(2) The Board may inspect the records.",
    ])
    assert clean_page_text(page).split("\n") == [
        "3. Duties of the maker. - (1) Every maker shall keep records,",
        "(a) of goods sold; and",
        "(b) of goods returned",
        "(2) The Board may inspect the records.",
    ]


def test_clean_pages_keeps_page_numbers_for_pages_that_become_empty():
    pages = [PageText(1, HINDI_SENTENCE), PageText(2, "(1) English text here.")]
    cleaned = clean_pages(pages)
    assert [p.page_number for p in cleaned] == [1, 2]
    assert cleaned[0].text == "" and cleaned[1].text == "(1) English text here."
