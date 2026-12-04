"""Step 2 of ingestion: clean raw PDF text without destroying legal structure.

The cleaner is deliberately conservative: it must never remove rule numbers,
sub-rule markers such as "(1)" or clause letters such as "(a)".

Official Indian Gazette PDFs add three kinds of noise that are handled here:

1. **Bilingual text.** The Hindi version comes first and the English version
   after it (sometimes sharing one page). GraphFuse works on English only.
   Deciding line by line is not enough: Hindi tables contain Latin-only fragments
   ("P<=155W:30mg", "* QEPR = Qp x Cf") that look like English. So every PAGE is first
   classified as Hindi, English, mixed or empty from its letter counts (``classify_pages``),
   and lines are then cleaned according to the section they sit in. Nothing is
   assumed from page numbers: each page is measured.
2. **Gazette furniture.** Running headers ("22 THE GAZETTE OF INDIA : EXTRAORDINARY
   [PART II-SEC. 3(i)]"), cover-page codes, signature blocks, the printer's
   "Uploaded by ..." footer and the digital-signature stamp.
3. **Footnotes** such as "Note. - The principal rules were published in ...".
4. **Table reading order.** In a table such as Schedule V (Sl. No. | Authority | Duties) the
   extractor emits each visual row as one line, so the words of a multi-line left-hand cell are
   interleaved with the right-hand text. ``repair_table_reading_order`` rebuilds such rows as
   "<serial> <complete left cell>" followed by the right-hand lines in their original order.
   Rows that already read correctly are left exactly as they are.

The notification footer ("[F. No. ...]" and the signatory) is kept out of clause text, but
``extract_notification_footer`` returns it so it is not lost.
"""
from __future__ import annotations

import re
import statistics
import unicodedata
from collections import Counter
from dataclasses import dataclass

from src.ingestion.pdf_extractor import PageText

# Prefixes where a hyphen at a line break is part of the word ("sub-rule").
_KEEP_HYPHEN_PREFIXES = {"sub", "non", "anti", "pre", "post", "co", "self", "inter", "e"}

_PAGE_NUMBER_LINE = re.compile(r"^\s*(?:page\s*)?\d{1,4}(?:\s*(?:of|/)\s*\d{1,4})?\s*$", re.IGNORECASE)
_HYPHEN_BREAK = re.compile(r"([A-Za-z]+)-\n([a-z]+)")

# --- Hindi detection ------------------------------------------------------------
_DEVANAGARI = re.compile(r"[\u0900-\u097F]")
# A line is "Hindi" when at least this share of its LETTERS (Devanagari + Latin) are Devanagari
# AND it contains no real English prose (see MIN_ENGLISH_WORDS_TO_KEEP). Any other line that
# contains Hindi is treated as English: the Hindi words are removed, every English word is kept.
# (Digits, brackets and rule markers never count as letters.)
HINDI_LINE_THRESHOLD = 0.5
# Hindi lines contain at most an acronym or a unit in Latin letters ("CPCB", "mg"). A line with this
# many ordinary lowercase English words ("of goods returned") is kept: when in doubt, never lose English.
MIN_ENGLISH_WORDS_TO_KEEP = 2
_ENGLISH_WORD = re.compile(r"\b[a-z]{2,}\b")

# --- Document-level language sections ---------------------------------------------
# Share of a page's letters that are Devanagari (Gazette furniture lines are not counted).
HINDI_PAGE_THRESHOLD = 0.85      # at or above: a Hindi page   (real Hindi pages measured 0.90-0.99)
ENGLISH_PAGE_THRESHOLD = 0.10    # at or below: an English page (real English pages measured 0.00-0.01)
MIN_PAGE_LETTERS = 30            # fewer letters than this: "empty" (no basis for a decision)
# A line with at least this many lowercase English words of 3+ letters is English prose
# ("the Central Government may ..."). Units and formulas ("mg", "mm", "Qp") are not prose.
# Prose lines are NEVER dropped by a section rule, even on a Hindi page.
MIN_PROSE_WORDS = 3
_PROSE_WORD = re.compile(r"\b[a-z]{3,}\b")

# Extraction artifact from the Hindi version of an Act citation: "1962 (1962 का 52)" breaks into
# pieces and a Latin-only piece like "1962 (1962" is left behind (seen in a Hindi table cell). English
# citations write "1962 (52 of 1962)", so a year immediately repeated inside a bracket never occurs in
# real English text. The English citation is kept; this fragment carries no extra information.
_YEAR_ECHO = re.compile(r"\b(\d{4})\s*\(\s*\1\b")

# --- Gazette boilerplate (a line matching any pattern is removed) -----------------
# Add a pattern here if you meet another recurring header/footer in your PDFs.
GAZETTE_BOILERPLATE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"THE GAZETTE OF INDIA\s*:\s*EXTRAORDINARY", re.IGNORECASE),  # running header
    re.compile(r"^\[?PART\s+II\s*[\u2014\u2013-]+\s*SEC"),                  # "[PART II-SEC. 3(i)]"
    re.compile(r"^\[?\s*\u092d\u093e\u0917\s*II"),                              # Hindi running header "[भाग II-..."
    re.compile(r"^PART\s+II\s*[\u2014\u2013-]+\s*Section\s*3"),              # cover page
    re.compile(r"^EXTRAORDINARY$"),
    re.compile(r"^PUBLISHED BY AUTHORITY$"),
    re.compile(r"^REGD\.?\s*No"),
    re.compile(r"^xxx\w*xxx$"),
    re.compile(r"^\d+\s*GI/\d{4}"),
    re.compile(r"^CG-DL-"),
    re.compile(r"^No\.\s*\d+\]\s*NEW DELHI", re.IGNORECASE),
    re.compile(r"Digitally signed by", re.IGNORECASE),
    re.compile(r"^Date:\s*\d{4}\.\d{2}\.\d{2}"),
    re.compile(r"^and Published by the Controller of Publications", re.IGNORECASE),
]
# When one of these lines appears, it and everything after it on that page is dropped.
_TRUNCATE_PAGE_FROM: list[re.Pattern[str]] = [
    re.compile(r"^Note\.?\s*[-\u2014\u2013:]?\s*The principal rules were published", re.IGNORECASE),
    re.compile(r"^Uploaded by Dte\.", re.IGNORECASE),
]
_FILE_NUMBER_LINE = re.compile(r"^\[?\s*F\.?\s*No\.?[^\]]*\]?\s*$", re.IGNORECASE)   # "[F. No. 12/136/2021-HSMD]"
_SIGNATURE_LINE = re.compile(
    r"^[A-Z][A-Za-z.' ]{2,60},\s*(?:Addl\.?|Additional|Joint|Special|Under)?\s*(?:Secy\.?|Secretary)\b.*$"
)


def _letter_counts(text: str) -> tuple[int, int]:
    """Return (Devanagari letters, other letters). Vowel marks, digits and punctuation are ignored."""
    devanagari = other = 0
    for ch in text:
        if ch.isalpha():
            if "\u0900" <= ch <= "\u097F":
                devanagari += 1
            else:
                other += 1
    return devanagari, other


def is_hindi_line(line: str) -> bool:
    """True if the line is mainly Hindi, i.e. it belongs to the Hindi version of the text."""
    if not _DEVANAGARI.search(line):
        return False
    devanagari, other = _letter_counts(line)
    if other == 0:                      # only Hindi letters (or stray Devanagari marks)
        return True
    if devanagari / (devanagari + other) < HINDI_LINE_THRESHOLD:
        return False
    # Hindi letters dominate, but a line holding real English words is kept (Hindi removed later).
    return len(_ENGLISH_WORD.findall(line)) < MIN_ENGLISH_WORDS_TO_KEEP


def remove_hindi_tokens(line: str) -> str:
    """Remove Hindi words from a line that is mainly English; keep every other word unchanged.

    A word that is mostly Devanagari is dropped. Stray Devanagari characters inside an
    otherwise Latin word are deleted from it (so a damaged word is repaired, not lost).
    """
    if not _DEVANAGARI.search(line):
        return line                     # English-only lines are returned untouched
    kept = []
    for token in line.split():
        if _DEVANAGARI.search(token):
            devanagari, other = _letter_counts(token)
            if devanagari and devanagari >= other:
                continue
            token = _DEVANAGARI.sub("", token)
        if token:
            kept.append(token)
    return " ".join(kept)


def is_year_echo_fragment(line: str) -> bool:
    """True for a leftover piece like "1962 (1962": a repeated year in a bracket and no letters at all."""
    return bool(_YEAR_ECHO.search(line)) and not any(ch.isalpha() for ch in line)


def is_english_prose(line: str) -> bool:
    """True if the line reads like an English sentence (not a unit, formula or table fragment)."""
    return len(_PROSE_WORD.findall(line)) >= MIN_PROSE_WORDS


@dataclass(frozen=True)
class PageLanguage:
    """Result of measuring one page. ``label`` is "hindi", "english", "mixed" or "empty"."""

    page_number: int
    label: str
    hindi_share: float          # Devanagari letters / all letters on the page
    devanagari_letters: int
    latin_letters: int


def classify_page(page: PageText) -> PageLanguage:
    """Measure the page's language from its letters. Gazette headers/cover codes are ignored."""
    devanagari = latin = 0
    for raw_line in page.text.splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line or is_boilerplate_line(line):
            continue
        d, other = _letter_counts(line)
        devanagari += d
        latin += other
    total = devanagari + latin
    share = devanagari / total if total else 0.0
    if total < MIN_PAGE_LETTERS:
        label = "empty"
    elif share >= HINDI_PAGE_THRESHOLD:
        label = "hindi"
    elif share <= ENGLISH_PAGE_THRESHOLD:
        label = "english"
    else:
        label = "mixed"
    return PageLanguage(page.page_number, label, share, devanagari, latin)


def classify_pages(pages: list[PageText]) -> list[PageLanguage]:
    """Classify every page. Each page is measured; page numbers are never used to guess."""
    return [classify_page(page) for page in pages]


def first_english_page(languages: list[PageLanguage]) -> int | None:
    """PDF page number where the English text starts (first English or mixed page), if any."""
    for language in languages:
        if language.label in ("english", "mixed"):
            return language.page_number
    return None


def is_boilerplate_line(line: str) -> bool:
    """True for Gazette running headers, cover codes, signature stamps and similar noise."""
    return any(pattern.search(line) for pattern in GAZETTE_BOILERPLATE_PATTERNS)


def _join_hyphenated(match: re.Match[str]) -> str:
    """Re-join words split across lines, e.g. 'recy-\\ncling' -> 'recycling'."""
    first, second = match.group(1), match.group(2)
    if first.lower() in _KEEP_HYPHEN_PREFIXES or len(first) < 3:
        return f"{first}-{second}"
    return f"{first}{second}"


# --- Table reading order ------------------------------------------------------------------------
# A table row starts with a serial number, then the left cell, then the right text, separated by gaps:
#   "  3.     Responsibilities     (1)   To ensure that e-waste ..."
_TABLE_ROW_START = re.compile(
    r"^(?P<lead>\s{0,6})(?P<serial>\d{1,2}\.)(?P<g1>\s{3,})(?P<second>\S.*?)(?P<g2>\s{3,})(?P<third>\S.*)$"
)
_TABLE_RUN = re.compile(r"\S.*?(?=\s{3,}\S|\s*$)")
_LEFT_MARGIN_TOLERANCE = 4     # a line starting this close to the left cell's margin has left-cell text
_RIGHT_COLUMN_TOLERANCE = 3    # text starting this far left of the right column's start is still "right"
_MAX_ROW_LINES = 80
_MIN_LEFT_CELL_SPAN = 8        # right text starts at least this many columns after the left cell
_MAX_LEFT_CELL_SPAN = 40       # ...and at most this many: the left cell must be a NARROW column
_RIGHT_COLUMN_SPREAD = 4       # all rows of one table start their right text within this many columns
_MIN_TABLE_ROWS = 2            # a single candidate row is never rewritten (too easy to misread)


def _first_column(line: str) -> int:
    return len(line) - len(line.lstrip())


def repair_table_reading_order(text: str) -> str:
    """Rebuild interleaved multi-line table cells in reading order. Everything else is untouched.

    How it works (on the page's own character columns, which the extractor preserves as spaces):
    1. Candidate rows are found by their first line: serial number + left text + right text.
       A candidate counts only if the left cell is narrow (right text starts 8-40 columns after
       it) AND at least two candidates on the page start their right text in the same column
       (within 4 columns). A justified sentence with one wide gap, or a lone row, never qualifies.
    2. The left cell's margin (L) and the right column's start (R) are measured from those rows.
    3. In each row, a line starting near L holds left-cell text; the part of it that starts at
       or beyond R is right-hand text. A line starting beyond L holds right-hand text only.
    4. A row is rewritten only if a line after its first line also carries left-cell text
       (the interleaving case). Rows that already read correctly are returned unchanged.
    The rewritten row is "<serial> <left cell>" followed by the right-hand lines in order.
    No word is added or removed, and order inside each cell is kept.
    """
    lines = text.split("\n")
    candidates: dict[int, tuple[int, int]] = {}
    for i, line in enumerate(lines):
        match = _TABLE_ROW_START.match(line)
        if match and _MIN_LEFT_CELL_SPAN <= match.start("third") - match.start("second") <= _MAX_LEFT_CELL_SPAN:
            candidates[i] = (match.start("second"), match.start("third"))
    if len(candidates) < _MIN_TABLE_ROWS:
        return text
    typical = statistics.median(third for _, third in candidates.values())
    accepted = {i: cols for i, cols in candidates.items() if abs(cols[1] - typical) <= _RIGHT_COLUMN_SPREAD}
    if len(accepted) < _MIN_TABLE_ROWS:
        return text
    starts = set(accepted)
    left_margin = min(second for second, _ in accepted.values())
    right_start = min(third for _, third in accepted.values())

    output: list[str] = []
    index = 0
    while index < len(lines):
        if index not in starts:
            output.append(lines[index])
            index += 1
            continue
        end = index + 1                          # the row ends at the next row, a left-margin line,
        while end < len(lines) and end - index < _MAX_ROW_LINES:   # or the "[F. No. ...]" footer
            candidate = lines[end]
            if (end in starts or _FILE_NUMBER_LINE.match(candidate.strip())
                    or (candidate.strip() and _first_column(candidate) < left_margin - 2)):
                break
            end += 1

        row = list(lines[index:end])
        serial = _TABLE_ROW_START.match(row[0]).group("serial")
        row[0] = row[0].replace(serial, " " * len(serial), 1)    # keep columns, remove the serial
        left: list[str] = []
        right: list[str] = []
        interleaved = False
        for position, line in enumerate(row):
            if not line.strip():
                continue
            if _first_column(line) > left_margin + _LEFT_MARGIN_TOLERANCE:
                right.append(line.strip())
                continue
            if position > 0:
                interleaved = True
            cut = next((m.start() for m in _TABLE_RUN.finditer(line)
                        if m.start() >= right_start - _RIGHT_COLUMN_TOLERANCE), None)
            if cut is None:
                left.append(line.strip())
            else:
                left.append(line[:cut].strip())
                right.append(line[cut:].strip())

        if interleaved:
            output.append(serial + " " + re.sub(r"\s+", " ", " ".join(part for part in left if part)))
            output.extend(right)
        else:
            output.extend(lines[index:end])
        index = end
    return "\n".join(output)


# --- Notification footer ---------------------------------------------------------------------------
_FILE_NUMBER_VALUE = re.compile(r"^\[\s*F\.?\s*No\.?\s*([^\]]+?)\s*\]$", re.IGNORECASE)
_SIGNATORY = re.compile(
    r"^([A-Z][A-Za-z.' ]{2,60}),\s*((?:Addl\.?|Additional|Joint|Special|Under)?\s*(?:Secy\.?|Secretary)\b.*)$"
)


@dataclass(frozen=True)
class NotificationFooter:
    """The "[F. No. ...]" reference and signatory that close a notification."""

    file_number: str
    signatory: str | None
    designation: str | None
    page_number: int


def extract_notification_footer(pages: list[PageText]) -> NotificationFooter | None:
    """Find the English footer of the notification on the RAW pages (last occurrence wins).

    The footer is not part of any rule, so the cleaner keeps it out of clause text; this
    function returns it separately so the document reference is not lost.
    """
    for page in reversed(pages):
        lines = [re.sub(r"\s+", " ", raw).strip() for raw in page.text.splitlines()]
        lines = [line for line in lines if line]
        for index in range(len(lines) - 1, -1, -1):
            match = _FILE_NUMBER_VALUE.match(lines[index])
            if not match:
                continue
            signatory = designation = None
            for follower in lines[index + 1:index + 3]:
                found = _SIGNATORY.match(follower)
                if found:
                    signatory, designation = found.group(1).strip(), found.group(2).strip()
                    break
            return NotificationFooter(match.group(1).strip(), signatory, designation, page.page_number)
    return None


# --- Audit: is a dropped Hindi-page fragment duplicated in the English text? -----------------------------
_VALUE_TOKEN = re.compile(r"[\u2264\u2265<>]|\d+(?:\.\d+)?|[A-Za-z]+")


def _value_tokens(text: str) -> list[str]:
    """Symbols, numbers, units and identifiers of a line, in order (Hindi characters ignored)."""
    return _VALUE_TOKEN.findall(_DEVANAGARI.sub(" ", text).replace("\u00d7", " x "))


def _is_subsequence(needle: list[str], haystack: list[str]) -> bool:
    remaining = iter(haystack)
    return all(token in remaining for token in needle)


def find_english_counterpart(dropped_line: str, english_pages: list[PageText]) -> tuple[int, str] | None:
    """Look for the same values on an English page; returns (PDF page, English text) or None.

    The dropped line's tokens (e.g. "<=", "17", "mm", "7", "mg"; at least three) must appear in the same order
    within one English line or two neighbouring lines (English text often wraps a value across
    two lines). This is an AUDIT HINT: read the returned English text and compare yourself.
    """
    # Drop a leading table label such as "4(ख)-I": its Hindi letter is removed above, which would
    # leave a stray "4( )" that has no English equivalent (the English label reads "(b)-I").
    label_free = re.sub(r"^\s*\d+\s*\(\s*\)", " ", _DEVANAGARI.sub(" ", dropped_line))
    needle = _value_tokens(label_free)
    if len(needle) < 3:                 # too little information to tell citations or values apart
        return None
    for page in english_pages:
        lines = [re.sub(r"\s+", " ", raw).strip() for raw in page.text.splitlines()]
        lines = [line for line in lines if line]
        windows = lines + [f"{a} {b}" for a, b in zip(lines, lines[1:])]
        for window in windows:
            if _is_subsequence(needle, _value_tokens(window)):
                return page.page_number, window
    return None


def _dropped_by_section(section: str, line: str, hindi_flags: list[bool], index: int) -> bool:
    """Section rule: should this (non-prose) line go because of where it sits?

    hindi  - the page is Hindi: its Latin-only fragments (units, formulas, table cells) belong to
             the Hindi tables and are dropped. English prose is still kept.
    mixed  - the page holds both languages: a non-prose line squeezed between two Hindi lines is a
             Hindi fragment and is dropped; everything else is handled line by line.
    other  - ("english", "auto") nothing extra: table rows such as "P<=155W:30mg" are real content.
    """
    if is_english_prose(line):
        return False
    if section == "hindi":
        return True
    if section == "mixed":
        before = index > 0 and hindi_flags[index - 1]
        after = index + 1 < len(hindi_flags) and hindi_flags[index + 1]
        return before and after
    return False


def clean_page_text(text: str, section: str = "auto") -> str:
    """Normalise one page of text and remove Hindi text and Gazette furniture.

    ``section`` is the page's language label from ``classify_pages`` ("hindi", "mixed",
    "english"). With the default "auto" only the line-by-line rules are applied.
    """
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00ad", "")      # soft hyphen
    text = text.replace("\u00a0", " ")     # non-breaking space
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if section != "hindi":
        text = repair_table_reading_order(text)    # needs the original spacing, so it runs first
    text = _HYPHEN_BREAK.sub(_join_hyphenated, text)

    lines = [re.sub(r"[ \t]+", " ", raw).strip() for raw in text.split("\n")]
    lines = [line for line in lines if line]
    hindi_flags = [is_hindi_line(line) for line in lines]

    cleaned_lines: list[str] = []
    expect_signature = False
    for index, line in enumerate(lines):
        if any(pattern.search(line) for pattern in _TRUNCATE_PAGE_FROM):
            break                                  # footnote / printer footer: drop the rest of the page
        if hindi_flags[index] or _dropped_by_section(section, line, hindi_flags, index):
            continue
        line = remove_hindi_tokens(line)           # mainly-English line: keep English, drop stray Hindi
        if not line or is_year_echo_fragment(line):
            continue
        if _PAGE_NUMBER_LINE.match(line):          # a line holding only a page number
            continue
        if is_boilerplate_line(line):
            continue
        if _FILE_NUMBER_LINE.match(line):          # "[F. No. ...]" is followed by the signatory's name
            expect_signature = True
            continue
        if expect_signature:
            expect_signature = False
            if _SIGNATURE_LINE.match(line):
                continue
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def find_dropped_latin_lines(text: str, section: str = "auto") -> list[str]:
    """Audit helper: lines with Latin letters or digits that did not survive cleaning unchanged.

    Gazette furniture, page numbers and Hindi-dominant lines are not listed. Use it to check
    that nothing important is lost when a page is dropped as Hindi.
    """
    kept = set(clean_page_text(text, section).split("\n"))
    dropped = []
    for raw in text.splitlines():
        line = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", raw)).strip()
        if (not line or line in kept or is_hindi_line(line) or is_boilerplate_line(line)
                or _PAGE_NUMBER_LINE.match(line)):
            continue
        if re.search(r"[A-Za-z0-9]", line):
            dropped.append(line)
    return dropped


def _normalise_for_comparison(line: str) -> str:
    """Replace digits so 'Page 3' and 'Page 4' count as the same header."""
    return re.sub(r"\d+", "#", line.lower()).strip()


def remove_repeated_lines(
    page_texts: list[str], edge_lines: int = 3, min_fraction: float = 0.6
) -> list[str]:
    """Drop running headers/footers that repeat on most pages.

    Only the first and last ``edge_lines`` lines of a page are candidates, so
    legal text in the middle of a page can never be removed by mistake.
    Documents with fewer than 3 pages are left untouched.
    """
    if len(page_texts) < 3:
        return page_texts

    counts: Counter[str] = Counter()
    split_pages = [text.split("\n") for text in page_texts]
    for lines in split_pages:
        edge = set(lines[:edge_lines]) | set(lines[-edge_lines:])
        counts.update(_normalise_for_comparison(line) for line in edge)

    threshold = max(2, int(len(page_texts) * min_fraction))
    repeated = {line for line, count in counts.items() if count >= threshold and line}

    result = []
    for lines in split_pages:
        # A line is dropped only if it sits in the header/footer zone AND repeats.
        kept = [
            line
            for position, line in enumerate(lines)
            if not (
                (position < edge_lines or position >= len(lines) - edge_lines)
                and _normalise_for_comparison(line) in repeated
            )
        ]
        result.append("\n".join(kept))
    return result


def clean_pages(pages: list[PageText]) -> list[PageText]:
    """Clean every page according to its language section, then remove running headers/footers.

    The input pages (and their RAW text) are not modified; page numbers are kept even when a
    page becomes empty.
    """
    languages = classify_pages(pages)
    cleaned = [
        clean_page_text(page.text, language.label if language.label in ("hindi", "mixed") else "auto")
        for page, language in zip(pages, languages)
    ]
    cleaned = remove_repeated_lines(cleaned)
    return [PageText(page.page_number, text) for page, text in zip(pages, cleaned)]
