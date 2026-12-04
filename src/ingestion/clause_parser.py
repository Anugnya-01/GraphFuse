"""Step 3 of ingestion: turn cleaned page text into structured clauses.

Indian rules follow a predictable layout::

    CHAPTER III
    RESPONSIBILITIES
    5. Responsibilities of the manufacturer. - All manufacturers shall, -
    (1) register on the portal;
    (2) collect e-waste ...
    6. Duties of producer. - (1) Every producer shall ...
        (a) first item;
        (b) second item;

* ``5.``      -> rule 5 (heading "Responsibilities of the manufacturer")
* ``(1)``     -> sub-rule 1
* ``(a)``     -> clause a   (``(i)``, ``(ii)`` stay inside their parent clause)

Original rules are split into one ``Clause`` per sub-rule, or per lettered
clause when a sub-rule has lettered clauses. The *lead-in* sentence ("All
manufacturers shall, -") is repeated at the start of each item so that every
clause stays understandable on its own.

Amendment notifications are structured differently ("In rule 5, for the
words ... substituted"). They are split into numbered *amendment items*, and
each item records which rules its instruction refers to in ``amends_rules``.
An item that inserts or omits individual entries of an existing schedule also
records them in ``amendment_operations`` (see ``find_schedule_entry_operations``).

The parser is heuristic. It never invents text, but unusual layouts can be
mis-split, so always spot-check ``data/processed/clauses_review.csv`` against the PDF.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import NamedTuple

from src.ingestion.pdf_extractor import PageText
from src.schemas import (
    OP_INSERT, OP_OMIT, TARGET_SCHEDULE_ENTRY, AmendmentOperation, Clause, DocumentInfo,
)

# --------------------------------------------------------------------------
# Regular expressions
# --------------------------------------------------------------------------
_RULE_START = re.compile(r"^(\d{1,3}[A-Z]?)\.\s+(.+)$")
# "Duties of producer.—(1) text"  /  "Duties. - text"  (heading, dash, then body)
_HEADING_DASH = re.compile(r"^([A-Z].{1,199}?)(?:\.\s*[-—–]+|\s+[—–]+)\s*(.*)$")
# "Definitions. (1) In these rules..."  (heading, full stop, then a numbered sub-rule)
_HEADING_THEN_SUBRULE = re.compile(r"^([A-Z][^.]{1,199}?)\.\s+(\(\d.*)$")
# "Duties of producer"  (heading alone on its line; a trailing full stop is optional)
_HEADING_ONLY = re.compile(r"^([A-Z][^.;:]{2,199}?)(\.?)\s*$")
# Second line of a heading that wrapped: "electronic equipment and parts. - (1) Every ..."
_HEADING_CONTINUATION_DASH = re.compile(r"^(.{0,200}?)(?:\.\s*[-—–]+|\s+[—–]+)\s*(.*)$")
_HEADING_CONTINUATION_SUBRULE = re.compile(r"^([^.]{0,200}?)\.\s+(\(\d.*)$")
_CHAPTER = re.compile(r"^CHAPTER\s+(?:[IVXL]+|\d+)\s*$")

_SUB_RULE = re.compile(r"^\((\d{1,3}[A-Z]{0,2})\)\s*(.*)$")
_CLAUSE_LETTER = re.compile(r"^\(([a-z])\)\s*(.*)$")
_SCHEDULE_HEADING = re.compile(
    r"^(?:THE\s+)?(?:(FIRST|SECOND|THIRD|FOURTH|FIFTH|SIXTH|SEVENTH)\s+SCHEDULE"
    r"|SCHEDULE[\s\-–—]*([IVXL]+|\d+))\b"
)
_AMENDMENT_ITEM = re.compile(r"^(\d{1,2})\.\s+(.*)$")
_AMENDMENT_SPLIT = re.compile(r"^\((?:[a-z]|[ivx]+)\)\s")
# The instruction of an amendment ends where the quoted new text begins.
_QUOTE_OR_NAMELY = re.compile(r"[“‘\"]|namely", re.IGNORECASE)
# A lead-in that introduces a list ends with a dash, colon or comma ("shall be responsible for -").
_ENDS_WITH_INTRODUCER = re.compile(r"[-—–:,]\s*$")

# --- Schedules inserted by an amendment ------------------------------------------------------------
# A whole-line heading such as  ‘‘Schedule-II A   SCHEDULE – II B   Schedule - II C   SCHEDULE - VI
# (leading quote marks allowed). Lines that merely mention a schedule ("specified in Schedule II B placed
# in the market ...") never match because the heading must be the entire line.
_AMENDMENT_SCHEDULE_HEADING = re.compile(
    r"^[\s‘’“”'\"]*(?i:schedule)[\s\-–—]*(?P<roman>[IVXL]+)(?:[\s\-–—]*(?P<letter>[A-Za-z]))?[\s‘’“”'\"]*$"
)
# The quoted insertion ends on a line that closes the quotation:  ...LIW2’’.   or  ...Board.”.
_CLOSING_QUOTE_END = re.compile(r"(?:’’|”|''|\")\.?$")
_INSERTS_SCHEDULE = re.compile(r"\bfollowing\s+Schedules?\b", re.IGNORECASE)
# "After Schedule - II to the said rules, the following Schedules shall be inserted"
_INSERT_AFTER_SCHEDULE = re.compile(
    r"\b(?i:after)\s+(?:the\s+)?(?i:schedule)[\s\-–—]+(?P<roman>[IVXL]+)(?:[\s\-–—]*(?P<letter>[A-Za-z])\b)?"
)

# --- Insertion / omission of individual entries of an existing schedule ---------------------------------
# Exactly two instruction shapes are supported, both taken from the real notifications:
#   INSERT  "(ii) in Schedule - II, after Sl. No. 35 and entries relating thereto, the following Sl. Nos. and
#            entries shall be inserted, namely: - ‘‘36. ... 37. ... ’’"                 (G.S.R. 61(E), item 2)
#   OMIT    "In Schedule-II to the said rules, in the Table, S.No. 37 and the entries relating thereto shall
#            be omitted."                                                                (G.S.R. 534(E), item 7)
# Only spacing / dash variants of these wordings are tolerated. Other wordings (for example "the entry 37 shall
# be omitted", several entries in one omission, or substitutions) produce no operation rather than a guess.
# The inserted entries are read ONLY from inside the quotation that follows "inserted, namely: -"; numbered text
# after the closing quotation marks (another sub-instruction, a note) is never part of them.
_SLNO = r"(?:Sl|S)\.?\s*No"
# "Schedule - II" / "Schedule-II" -> roman "II". A lettered schedule ("Schedule II A") is NOT matched: it is a
# different schedule, so it must never be reported as Schedule II.
_ENTRY_SCHEDULE = r"(?i:schedule)[\s\-–—]*(?P<roman>[IVXL]+)\b(?![\s\-–—]*[A-Za-z]\b)"
# Text between the schedule name and the key phrase may not cross a quotation mark or a ";" (the end of a sub-instruction).
_ENTRY_GAP = r"(?P<gap>[^‘’“”'\";]{0,200}?)"
_INSERT_ENTRIES = re.compile(
    r"\b(?i:in)\s+" + _ENTRY_SCHEDULE + _ENTRY_GAP
    + r"\b(?i:the\s+following)\s+" + _SLNO + r"s?\.?\s+and\s+entries\s+shall\s+be\s+inserted"
)
_OMIT_ENTRY = re.compile(
    r"\b(?i:in)\s+" + _ENTRY_SCHEDULE + _ENTRY_GAP
    + r"\b" + _SLNO + r"\.?\s*(?P<number>\d{1,3})\s+and\s+(?:the\s+)?entries\s+relating\s+thereto\s+shall\s+be\s+omitted"
)
_AFTER_ENTRY = re.compile(r"\b(?i:after)\s+" + _SLNO + r"\.?\s*(?P<number>\d{1,3})\b")
# A serial number that starts an inserted entry: "36. Cadmium ...", also directly after an opening quotation mark.
_ENTRY_NUMBER = re.compile(r"(?<![\w/.\-])(\d{1,3})\.\s+(?=\S)")
# The quotation that holds the inserted entries: a few words ("namely: -") then the opening quotation marks.
_QUOTE_OPENING = re.compile(r"^[^‘’“”'\"]{0,60}(?P<opening>[‘’“”'\"]+)")
# Each kind of opening quotation mark is closed by its own kind, repeated the same number of times (‘‘ ... ’’).
_QUOTE_CLOSER = {"‘": "’", "’": "’", "“": "”", "”": "”", "'": "'", '"': '"'}

_RULE_LIST = re.compile(
    r"\b(?i:rules?)\s+((?:\d{1,3}[A-Z]?)(?:\s*(?:,|and|to|or)\s*\d{1,3}[A-Z]?)*)\b"
)
_NUMBER_OR_RANGE = re.compile(r"(\d{1,3}[A-Z]?)(?:\s+to\s+(\d{1,3}[A-Z]?))?")
_SCHEDULE_REF = re.compile(r"\b(?i:schedule)[\s\-–]+(?:([IVXL]+)\b|(\d+)\b)")

_ORDINAL_TO_ROMAN = {
    "FIRST": "I", "SECOND": "II", "THIRD": "III", "FOURTH": "IV",
    "FIFTH": "V", "SIXTH": "VI", "SEVENTH": "VII",
}
_LEAD_IN_MAX_CHARS = 300
_MAX_CHAPTER_TITLE_LINES = 5

# --- Schedule chunking ---------------------------------------------------------------------------
# A schedule entry starts with a serial number ("5. Responsibilities of ...") or a roman-numeral
# category ("(vi) Medical Devices ..."). Lettered items "(a)" stay with their parent entry.
_SCHEDULE_ENTRY_START = re.compile(r"^(?:\d{1,2}\.(?:\s|\([a-z]\))|\((?:i|ii|iii|iv|v|vi|vii|viii|ix|x)\)\s)")
# A line that ends a sentence (". ;") or a table row (a code such as "ITEW18", "CEEW17"). A colon is
# NOT a safe cut: it introduces a list that must stay with its lead-in.
_CLEAN_LINE_END = re.compile(r"(?:[.;]|\b[A-Z]{2,6}\d+)$")
_SCHEDULE_OVERSIZE_FACTOR = 1.5   # an entry up to 1.5 x max_chars is kept whole
_SCHEDULE_MIN_SPLIT_FILL = 0.4    # when splitting a huge entry, do not cut before 40% of max_chars


# --------------------------------------------------------------------------
# Reference helpers (also used by the knowledge-graph module)
# --------------------------------------------------------------------------
def find_rule_numbers(text: str) -> list[str]:
    """Find rule numbers mentioned in text: 'rule 5', 'rules 3 and 4A', 'rules 3 to 5'.

    Returns numbers in order of first appearance, without duplicates.
    """
    found: list[str] = []
    for list_match in _RULE_LIST.finditer(text):
        for number_match in _NUMBER_OR_RANGE.finditer(list_match.group(1)):
            start, end = number_match.group(1), number_match.group(2)
            numbers = [start]
            if end and start.isdigit() and end.isdigit() and 0 < int(end) - int(start) <= 30:
                numbers = [str(n) for n in range(int(start), int(end) + 1)]
            elif end:
                numbers = [start, end]
            for number in numbers:
                if number not in found:
                    found.append(number)
    return found


def find_schedule_refs(text: str) -> list[str]:
    """Find schedule references such as 'Schedule I' or 'Schedule-II' (returned as 'Schedule II')."""
    found: list[str] = []
    for match in _SCHEDULE_REF.finditer(text):
        label = f"Schedule {match.group(1) or match.group(2)}"
        if label not in found:
            found.append(label)
    return found


def _split_rule_number(number: str) -> tuple[int, str]:
    match = re.match(r"(\d+)([A-Z]*)", number)
    return (int(match.group(1)), match.group(2)) if match else (0, "")


def find_rule_number_gaps(clauses: list[Clause]) -> list[str]:
    """Warnings for jumps in the rule numbering of original rules (e.g. 15 -> 17).

    Real rule books number their rules 1, 2, 3 ... without gaps, so a jump usually
    means the parser missed a rule heading.
    """
    warnings: list[str] = []
    for doc_id in dict.fromkeys(c.doc_id for c in clauses if not c.is_amendment):
        numbers = sorted({
            _split_rule_number(c.rule_number)[0]
            for c in clauses
            if c.doc_id == doc_id and c.rule_number and c.rule_number[0].isdigit()
        })
        for previous, current in zip(numbers, numbers[1:]):
            if current - previous > 1:
                warnings.append(
                    f"{doc_id}: rule numbering jumps from {previous} to {current}; "
                    "a rule heading may have been missed."
                )
    return warnings


# --------------------------------------------------------------------------
# Original rules
# --------------------------------------------------------------------------
class _RuleLine(NamedTuple):
    number: str
    heading: str
    remainder: str          # body text that follows the heading on the same line
    complete: bool          # False if the heading may continue on the next line


def _split_rule_line(line: str) -> _RuleLine | None:
    """Recognise the many ways a rule heading line is written. Returns None if it is not one."""
    start = _RULE_START.match(line)
    if not start:
        return None
    number, rest = start.group(1), start.group(2).strip()

    match = _HEADING_DASH.match(rest)
    if match:
        return _RuleLine(number, match.group(1).strip(" .:-—–"), match.group(2), True)
    match = _HEADING_THEN_SUBRULE.match(rest)
    if match:
        return _RuleLine(number, match.group(1).strip(), match.group(2), True)
    match = _HEADING_ONLY.match(rest)
    if match:
        # No full stop at the end means the heading probably wraps onto the next line.
        return _RuleLine(number, match.group(1).strip(), "", bool(match.group(2)))
    return None


@dataclass
class _Block:
    """A run of text that shares one (rule, sub-rule, clause) position."""

    kind: str                       # "preamble" | "rule" | "schedule"
    rule_number: str | None
    heading: str | None
    sub_rule: str | None
    clause_label: str | None
    page_start: int
    page_end: int
    lines: list[str] = field(default_factory=list)


class _RuleParser:
    """Line-by-line state machine that groups text into ``_Block`` objects."""

    def __init__(self) -> None:
        self.blocks: list[_Block] = []
        self._current: _Block | None = None
        self._mode = "preamble"
        self._rule_number: str | None = "Preamble"
        self._heading: str | None = None
        self._sub_rule: str | None = None
        self._clause_label: str | None = None
        self._last_rule: tuple[int, str] | None = None
        self._pending_heading: tuple[str, str, int, int] | None = None  # number, heading, page, lines used
        self._chapter_title_lines_left = 0

    # -- block bookkeeping -------------------------------------------------
    def _flush(self) -> None:
        if self._current and any(line.strip() for line in self._current.lines):
            self.blocks.append(self._current)
        self._current = None

    def _start_block(self, page: int) -> None:
        self._flush()
        self._current = _Block(
            kind=self._mode, rule_number=self._rule_number, heading=self._heading,
            sub_rule=self._sub_rule, clause_label=self._clause_label,
            page_start=page, page_end=page,
        )

    def _append(self, page: int, text: str) -> None:
        if self._current is None:
            self._start_block(page)
        assert self._current is not None
        self._current.lines.append(text)
        self._current.page_end = page

    # -- acceptance guards (reduce false positives) ------------------------
    def _accept_rule(self, number: str) -> bool:
        value = _split_rule_number(number)
        if self._last_rule is None:
            return value[0] <= 5
        last_int, last_suffix = self._last_rule
        return (value > (last_int, last_suffix)) and (value[0] - last_int <= 5)

    def _accept_sub_rule(self, number: str) -> bool:
        if self._rule_number in (None, "Preamble"):
            return False
        if self._sub_rule is None:
            return number == "1"
        new, old = _split_rule_number(number), _split_rule_number(self._sub_rule)
        # Next number ("3" after "2") or a later suffix of the same number ("2A" after "2").
        return (new[0] == old[0] + 1 and new[1] == "") or (new[0] == old[0] and new[1] > old[1])

    def _accept_clause_letter(self, letter: str) -> bool:
        if self._rule_number in (None, "Preamble"):
            return False
        if self._clause_label is None:
            return letter == "a"
        # Only the very next letter is accepted. A line such as "(c) of sub-rule (3);" that
        # merely continues a wrapped sentence is therefore kept as text, not a new clause.
        return ord(letter) - ord(self._clause_label) == 1

    # -- opening a rule ------------------------------------------------------
    def _open_rule(self, page: int, number: str, heading: str, remainder: str) -> None:
        self._mode = "rule"
        self._rule_number = number
        self._heading = heading.strip(" .:-—–")
        self._sub_rule, self._clause_label = None, None
        self._last_rule = _split_rule_number(number)
        self._chapter_title_lines_left = 0
        self._start_block(page)
        if remainder:
            self.feed(page, remainder)          # e.g. "(1) Every producer shall ..."

    def _continue_pending_heading(self, page: int, line: str) -> bool:
        """Try to finish a heading that wrapped onto this line. Returns True if the line was used."""
        assert self._pending_heading is not None
        number, heading, start_page, used = self._pending_heading
        for pattern in (_HEADING_CONTINUATION_DASH, _HEADING_CONTINUATION_SUBRULE):
            match = pattern.match(line)
            if match:
                self._pending_heading = None
                self._open_rule(start_page, number, f"{heading} {match.group(1)}".strip(),
                                match.group(2))
                return True
        looks_like_more_heading = (not line.endswith((".", ";", ":")) and len(line) <= 150
                                   and not _SUB_RULE.match(line) and not _CLAUSE_LETTER.match(line))
        if looks_like_more_heading and used < 3:
            self._pending_heading = (number, f"{heading} {line}", start_page, used + 1)
            return True
        self._pending_heading = None
        self._open_rule(start_page, number, heading, "")   # heading was complete after all
        return False                                       # the current line is ordinary body text

    # -- main entry --------------------------------------------------------
    def feed(self, page: int, raw_line: str) -> None:
        line = raw_line.strip()
        if not line:
            return

        if self._pending_heading is not None and self._continue_pending_heading(page, line):
            return

        schedule = _SCHEDULE_HEADING.match(line)
        if schedule:
            ordinal, roman_or_number = schedule.groups()
            label = _ORDINAL_TO_ROMAN.get(ordinal or "", roman_or_number)
            self._mode = "schedule"
            self._rule_number = f"Schedule {label}"
            self._heading, self._sub_rule, self._clause_label = None, None, None
            self._chapter_title_lines_left = 0
            self._start_block(page)
            return

        if self._mode != "schedule":
            if _CHAPTER.match(line):
                # "CHAPTER III" and its title are not part of any rule: close the open block
                # and skip the title lines that follow (until the next rule heading).
                self._flush()
                self._chapter_title_lines_left = _MAX_CHAPTER_TITLE_LINES
                return

            rule_line = _split_rule_line(line)
            if rule_line and self._accept_rule(rule_line.number):
                if rule_line.complete:
                    self._open_rule(page, rule_line.number, rule_line.heading, rule_line.remainder)
                else:
                    # Possibly a wrapped heading: wait for the next line before deciding.
                    self._pending_heading = (rule_line.number, rule_line.heading, page, 1)
                    self._flush()
                return

            if self._chapter_title_lines_left > 0:
                if not line.endswith(".") and len(line) <= 120:
                    self._chapter_title_lines_left -= 1
                    return                      # a chapter title line: discard
                self._chapter_title_lines_left = 0

            sub = _SUB_RULE.match(line)
            if sub and self._accept_sub_rule(sub.group(1)):
                self._sub_rule, self._clause_label = sub.group(1), None
                self._start_block(page)
                if sub.group(2):
                    self._append(page, sub.group(2))
                return

            clause = _CLAUSE_LETTER.match(line)
            if clause and self._accept_clause_letter(clause.group(1)):
                self._clause_label = clause.group(1)
                self._start_block(page)
                if clause.group(2):
                    self._append(page, clause.group(2))
                return

        self._append(page, line)

    def finish(self) -> list[_Block]:
        if self._pending_heading is not None:       # document ended right after a heading
            number, heading, start_page, _ = self._pending_heading
            self._pending_heading = None
            self._open_rule(start_page, number, heading, "")
        self._flush()
        return self.blocks


def _join(lines: list[str]) -> str:
    return re.sub(r"\s+", " ", " ".join(lines)).strip()


def _chunk_lines(lines: list[str], max_chars: int) -> list[tuple[str, int]]:
    """Group lines into chunks of roughly ``max_chars``. Returns (text, first_line_index)."""
    chunks: list[tuple[str, int]] = []
    buffer: list[str] = []
    start_index = 0
    for index, line in enumerate(lines):
        if buffer and len(_join(buffer + [line])) > max_chars:
            chunks.append((_join(buffer), start_index))
            buffer, start_index = [], index
        buffer.append(line)
    if buffer:
        chunks.append((_join(buffer), start_index))
    return chunks


def _schedule_units(lines: list[str]) -> list[list[str]]:
    """Split schedule lines into logical units: one per numbered / roman-numeral entry.

    Heading lines before the first entry (e.g. "[See rule 17]", the table header) travel with the
    first entry, so a heading is never separated from its content.
    """
    units: list[list[str]] = []
    for line in lines:
        if _SCHEDULE_ENTRY_START.match(line) and units and units[-1]:
            units.append([])
        if not units:
            units.append([])
        units[-1].append(line)
    if len(units) > 1 and not _SCHEDULE_ENTRY_START.match(units[0][0]):
        units[1] = units[0] + units[1]
        units.pop(0)
    return units


def _split_oversized_unit(lines: list[str], max_chars: int) -> list[str]:
    """Split one entry that is far larger than max_chars, preferring sentence / table-row ends.

    Cut points, in order of preference: the last clean line end that fits within max_chars (and
    fills at least 40% of it); else the first clean line end up to 1.5 x max_chars; else a hard
    cut at max_chars (the old behaviour). Every line is kept exactly once and in order.
    """
    hard_limit = int(max_chars * _SCHEDULE_OVERSIZE_FACTOR)
    chunks: list[str] = []
    start = 0
    while start < len(lines):
        end = len(lines) - 1
        best_within: int | None = None
        for i in range(start, len(lines)):
            size = len(_join(lines[start:i + 1]))
            clean = bool(_CLEAN_LINE_END.search(lines[i]))
            if size <= max_chars:
                if clean and size >= _SCHEDULE_MIN_SPLIT_FILL * max_chars:
                    best_within = i
                continue
            if best_within is not None:
                end = best_within
            else:
                end = i - 1 if i > start else i                      # hard cut unless a clean end is near
                for j in range(i, len(lines)):
                    if len(_join(lines[start:j + 1])) > hard_limit:
                        break
                    if _CLEAN_LINE_END.search(lines[j]):
                        end = j
                        break
            break
        chunks.append(_join(lines[start:end + 1]))
        start = end + 1
    return chunks


def _chunk_schedule_lines(lines: list[str], max_chars: int) -> list[tuple[str, int]]:
    """Chunk a schedule (Schedule I-V) along its logical units instead of at an arbitrary length.

    Whole entries are packed into chunks of up to max_chars; an entry that does not fit starts a
    new chunk. An entry up to 1.5 x max_chars is kept intact; a larger one is split at sentence or
    table-row ends. The chunk texts joined in order equal the original text exactly.
    Returns (text, index of the chunk's first line).
    """
    chunks: list[tuple[str, int]] = []
    buffer: list[str] = []
    buffer_start = 0
    offset = 0
    for unit in _schedule_units(lines):
        unit_start = offset
        offset += len(unit)
        if len(_join(unit)) > max_chars * _SCHEDULE_OVERSIZE_FACTOR:
            if buffer:
                chunks.append((_join(buffer), buffer_start))
                buffer = []
            for text in _split_oversized_unit(unit, max_chars):
                chunks.append((text, unit_start))
            continue
        if buffer and len(_join(buffer + unit)) > max_chars:
            chunks.append((_join(buffer), buffer_start))
            buffer = []
        if not buffer:
            buffer_start = unit_start
        buffer.extend(unit)
    if buffer:
        chunks.append((_join(buffer), buffer_start))
    return chunks


def _quoted_entries_text(text_after_instruction: str) -> str | None:
    """The text inside the quotation that follows an insertion instruction (None if there is no quotation).

    ``text_after_instruction`` starts right after "... shall be inserted". The quotation ends at the first
    closing quotation marks that match the opening ones (‘‘ ... ’’, “ ... ”, '' ... '', " ... "). A single
    apostrophe or a differently styled quotation inside an entry therefore does not end it. If the closing marks
    are missing (lost in extraction) the rest of the text is used.
    """
    opening = _QUOTE_OPENING.match(text_after_instruction)
    if not opening:
        return None
    marks = opening.group("opening")
    start = opening.end()
    end = text_after_instruction.find(_QUOTE_CLOSER[marks[0]] * len(marks), start)
    return text_after_instruction[start:] if end == -1 else text_after_instruction[start:end]


def _inserted_entry_numbers(quoted_text: str, after_entry: int | None) -> list[int]:
    """Serial numbers of the entries in the quoted new text: a run of consecutive numbers.

    The run must start right after the entry the insertion is placed after ("after Sl. No. 35" -> 36). Numbers
    that are not the next in the run (a stray "2. " inside an entry) are ignored.
    """
    expected_first = after_entry + 1 if after_entry is not None else None
    entries: list[int] = []
    for match in _ENTRY_NUMBER.finditer(quoted_text):
        number = int(match.group(1))
        if not entries:
            if expected_first is None or number == expected_first:
                entries.append(number)
        elif number == entries[-1] + 1:
            entries.append(number)
    return entries


def find_schedule_entry_operations(text: str) -> list[AmendmentOperation]:
    """Insertions and omissions of individual schedule entries named in an amendment instruction.

    Works on the text only (no document or clause ids). Supports the two confirmed wordings described next to
    ``_INSERT_ENTRIES`` and ``_OMIT_ENTRY``; anything else returns an empty list. Each operation appears once
    in the result, in the order of the text.
    """
    found: list[tuple[int, AmendmentOperation]] = []
    for match in _INSERT_ENTRIES.finditer(text):
        after = _AFTER_ENTRY.search(match.group("gap"))
        quoted = _quoted_entries_text(text[match.end():])
        entries = (_inserted_entry_numbers(quoted, int(after.group("number")) if after else None)
                   if quoted is not None else [])
        if entries:      # no quotation or no entry numbers found -> no operation (never an INSERT with nothing in it)
            found.append((match.start(), AmendmentOperation(
                OP_INSERT, TARGET_SCHEDULE_ENTRY, f"Schedule {match.group('roman')}", entries)))
    for match in _OMIT_ENTRY.finditer(text):
        found.append((match.start(), AmendmentOperation(
            OP_OMIT, TARGET_SCHEDULE_ENTRY, f"Schedule {match.group('roman')}", [int(match.group("number"))])))

    operations: list[AmendmentOperation] = []
    seen: set[tuple] = set()
    for _, operation in sorted(found, key=lambda pair: pair[0]):
        key = (operation.operation, operation.target_type, operation.schedule, tuple(operation.entries))
        if key not in seen:
            seen.add(key)
            operations.append(operation)
    return operations


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _reference_for(rule: str | None, sub_rule: str | None, label: str | None) -> str:
    if rule is None:
        return "Unknown"
    if rule.startswith(("Schedule", "Preamble")):
        return rule
    ref = f"Rule {rule}"
    if sub_rule:
        ref += f"({sub_rule})"
    if label:
        ref += f"({label})"
    return ref


def _parse_original(info: DocumentInfo, pages: list[PageText], max_chars: int) -> list[Clause]:
    parser = _RuleParser()
    for page in pages:
        for line in page.text.split("\n"):
            parser.feed(page.page_number, line)
    blocks = parser.finish()

    clauses: list[Clause] = []
    used_ids: set[str] = set()
    lead_ins: dict[tuple[str | None, str | None], str] = {}   # (rule, sub-rule) -> lead-in for lettered clauses
    rule_lead_ins: dict[str | None, str] = {}                  # rule -> lead-in for numbered sub-rules

    def make_clause(ref: str, text: str, block: _Block, part: int = 0) -> Clause:
        base = f"{info.doc_id}::{_slug(ref)}" + (f"_p{part + 1}" if part else "")
        clause_id, counter = base, 2
        while clause_id in used_ids:  # guarantee unique ids even for odd layouts
            clause_id, counter = f"{base}_{counter}", counter + 1
        used_ids.add(clause_id)
        return Clause(
            clause_id=clause_id, doc_id=info.doc_id, document_name=info.document_name,
            document_date=info.document_date, document_year=info.document_year,
            is_amendment=False, clause_ref=ref, text=text,
            page_start=block.page_start, page_end=block.page_end,
            rule_number=block.rule_number, rule_heading=block.heading,
            sub_rule=block.sub_rule, clause_label=block.clause_label,
        )

    def followed_by(index: int, rule: str | None, predicate) -> bool:
        return any(
            later.kind == "rule" and later.rule_number == rule and predicate(later)
            for later in blocks[index + 1:index + 80]
        )

    for index, block in enumerate(blocks):
        if block.kind in ("preamble", "schedule"):
            chunker = _chunk_schedule_lines if block.kind == "schedule" else _chunk_lines
            for part, (text, _) in enumerate(chunker(block.lines, max_chars)):
                ref = _reference_for(block.rule_number, None, None)
                if part:
                    ref = f"{ref} [part {part + 1}]"
                clauses.append(make_clause(ref, text, block, part=part))
            continue

        text = _join(block.lines)
        if not text:
            continue
        key = (block.rule_number, block.sub_rule)

        if block.clause_label is None:
            # (1) A lead-in followed by lettered clauses: "(1) In these rules,—" then (a), (b) ...
            if followed_by(index, block.rule_number,
                           lambda b: b.sub_rule == block.sub_rule and b.clause_label is not None):
                lead_ins[key] = text[:_LEAD_IN_MAX_CHARS]
                continue
            # (2) A rule-level lead-in followed by numbered sub-rules: "All manufacturers shall, -" then (1), (2) ...
            if (block.sub_rule is None and _ENDS_WITH_INTRODUCER.search(text)
                    and followed_by(index, block.rule_number, lambda b: b.sub_rule is not None)):
                rule_lead_ins[block.rule_number] = text[:_LEAD_IN_MAX_CHARS]
                continue
            if block.sub_rule is not None and block.rule_number in rule_lead_ins:
                text = f"{rule_lead_ins[block.rule_number]} {text}"
            ref = _reference_for(block.rule_number, block.sub_rule, None)
            clauses.append(make_clause(ref, text, block))
        else:
            lead_in = lead_ins.get(key, "")
            full_text = f"{lead_in} {text}".strip()
            ref = _reference_for(block.rule_number, block.sub_rule, block.clause_label)
            clauses.append(make_clause(ref, full_text, block))
    return clauses


# --------------------------------------------------------------------------
# Amendment notifications
# --------------------------------------------------------------------------
def _amendment_targets(text: str) -> list[str]:
    """Rules/schedules an amendment item changes, taken from its *instruction* only.

    "In rule 15, after sub-rule (6), the following sub-rules shall be inserted, namely: -
    '(7) ... under rule 22 ...'" changes rule 15. The mention of rule 22 sits inside the
    quoted new text, so only the part before the first quotation mark / "namely" is used.
    """
    cut = _QUOTE_OR_NAMELY.search(text)
    instruction = text[:cut.start()] if cut and cut.start() >= 20 else text
    return find_rule_numbers(instruction) + find_schedule_refs(instruction)


def _schedule_label(line: str) -> str | None:
    """"‘‘Schedule-II A" -> "Schedule II-A";  "SCHEDULE - VI" -> "Schedule VI";  other lines -> None."""
    match = _AMENDMENT_SCHEDULE_HEADING.match(line)
    if not match:
        return None
    label = f"Schedule {match.group('roman')}"
    return f"{label}-{match.group('letter').upper()}" if match.group("letter") else label


def _insert_after_anchor(instruction: str) -> str | None:
    """The schedule an insertion is placed after: "After Schedule - II ..., the following Schedules ..." -> "Schedule II"."""
    match = _INSERT_AFTER_SCHEDULE.search(instruction)
    if not match:
        return None
    label = f"Schedule {match.group('roman')}"
    return f"{label}-{match.group('letter').upper()}" if match.group("letter") else label


def _chunk_line_ranges(lines: list[str], texts: list[str]) -> list[tuple[int, int]]:
    """Line range (start, end) covered by each chunk text. Chunks are contiguous slices of ``lines``."""
    ranges: list[tuple[int, int]] = []
    start = 0
    for text in texts:
        end = start + 1
        while end < len(lines) and _join(lines[start:end]) != text:
            end += 1
        ranges.append((start, end))
        start = end
    return ranges


def _parse_amendment(info: DocumentInfo, pages: list[PageText], max_chars: int) -> list[Clause]:
    """Split an amendment notification into instruction items and inserted schedules.

    Instruction items ("2. In rule 5, after clause (3), ...") are numbered 1, 2, 3 ... and record the
    rules they touch. An instruction may insert whole schedules ("After Schedule - II ..., the following
    Schedules shall be inserted, namely: - ‘‘Schedule-II A ... "). Inside such a quotation the lines are
    numbered too (1., 2., ... 85.), so their numbers can coincide with the next instruction number; they
    are therefore NOT instructions. While a quoted schedule is open, numbered lines are entries of that
    schedule, and each schedule heading starts a new, separately labelled schedule record. The quotation
    ends where a line closes it (...’’. or ...”.). Every line goes to exactly one record, in source order.
    """
    flat = [(page.page_number, raw.strip()) for page in pages for raw in page.text.split("\n") if raw.strip()]

    preamble = {"kind": "item", "label": "Preamble", "lines": [], "page_start": 1, "page_end": 1, "introduces": []}
    ordered: list[dict] = [preamble]          # items and schedules in source order
    current_item = preamble                   # latest instruction item (the one that introduces schedules)
    open_schedule: dict | None = None
    last_number = 0

    for position, (page_number, line) in enumerate(flat):
        next_line = flat[position + 1][1] if position + 1 < len(flat) else ""
        label = _schedule_label(line)
        if label and (open_schedule is not None or next_line.startswith("[See")
                      or _INSERTS_SCHEDULE.search(" ".join(current_item["lines"]))):
            if open_schedule is not None:      # next schedule of the same insertion: placed after the previous one
                owner, anchor = open_schedule["owner"], open_schedule["label"]
            else:
                owner = current_item
                anchor = _insert_after_anchor(" ".join(current_item["lines"]))
            open_schedule = {"kind": "schedule", "label": label, "lines": [line], "pages": [page_number],
                             "owner": owner, "anchor": anchor}
            owner["introduces"].append(label)
            ordered.append(open_schedule)
            continue

        if open_schedule is not None:           # inside the quoted schedules: no instruction items here
            open_schedule["lines"].append(line)
            open_schedule["pages"].append(page_number)
            if _CLOSING_QUOTE_END.search(line):
                open_schedule = None
            continue

        match = _AMENDMENT_ITEM.match(line)
        if match and int(match.group(1)) == last_number + 1:
            last_number += 1
            current_item = {"kind": "item", "label": f"Amendment item {last_number}", "lines": [line],
                            "page_start": page_number, "page_end": page_number, "introduces": []}
            ordered.append(current_item)
            continue
        if ordered[-1]["kind"] == "schedule":   # text after a closed schedule: keep it after the schedule text
            current_item = {"kind": "item", "label": f"{current_item['label']} [continued]", "lines": [],
                            "page_start": page_number, "page_end": page_number, "introduces": []}
            ordered.append(current_item)
        if not current_item["lines"]:
            current_item["page_start"] = page_number
        current_item["lines"].append(line)
        current_item["page_end"] = page_number

    clauses: list[Clause] = []
    used_ids: set[str] = set()

    def unique_id(ref: str) -> str:
        base, counter = f"{info.doc_id}::{_slug(ref)}", 2
        clause_id = base
        while clause_id in used_ids:
            clause_id, counter = f"{base}_{counter}", counter + 1
        used_ids.add(clause_id)
        return clause_id

    for segment in ordered:
        if segment["kind"] == "schedule":
            lines = segment["lines"]
            texts = [text for text, _ in _chunk_schedule_lines(lines, max_chars)]
            for part, (text, (first, last)) in enumerate(zip(texts, _chunk_line_ranges(lines, texts))):
                ref = segment["label"] + (f" [part {part + 1}]" if part else "")
                chunk_pages = segment["pages"][first:last]
                clauses.append(Clause(
                    clause_id=unique_id(ref), doc_id=info.doc_id, document_name=info.document_name,
                    document_date=info.document_date, document_year=info.document_year,
                    is_amendment=True, clause_ref=ref, text=text,
                    page_start=min(chunk_pages), page_end=max(chunk_pages),
                    rule_number=None, rule_heading=None,
                    amends_rules=[],              # the entries of an inserted schedule amend nothing
                    amends_document_ids=list(info.amends_document_ids),
                    schedule=segment["label"], amendment_item=segment["owner"]["label"],
                    insert_after_schedule=segment["anchor"],
                ))
            continue

        lines = segment["lines"]
        if not lines:
            continue
        # Split very long items at "(a)" / "(i)" boundaries, repeating the first line as context.
        pieces: list[str] = []
        if len(_join(lines)) <= max_chars:
            pieces = [_join(lines)]
        else:
            lead = lines[0][:_LEAD_IN_MAX_CHARS]
            group: list[str] = []
            for line in lines[1:]:
                if _AMENDMENT_SPLIT.match(line) and group and len(_join(group)) > 200:
                    pieces.append(_join([lead] + group))
                    group = []
                group.append(line)
            pieces.append(_join([lead] + group))

        # An instruction that inserts schedules only gives their position ("After Schedule - II"); that is
        # not an amendment of Schedule II, so the anchor is not recorded as an amended target.
        anchors = {sched["anchor"].split("-")[0] for sched in ordered
                   if sched["kind"] == "schedule" and sched["owner"] is segment and sched["anchor"]}
        # Schedule-entry operations are read once from the WHOLE instruction and stored on its first piece (like
        # introduces_schedules). Reading each piece separately would repeat an operation that sits in the lead-in
        # line, which is copied to every piece.
        operations = [] if segment["label"] == "Preamble" else find_schedule_entry_operations(_join(lines))
        for part, text in enumerate(pieces):
            ref = segment["label"] + (f" [part {part + 1}]" if part else "")
            targets = _amendment_targets(text) if segment["label"] != "Preamble" else []
            clauses.append(Clause(
                clause_id=unique_id(ref), doc_id=info.doc_id, document_name=info.document_name,
                document_date=info.document_date, document_year=info.document_year,
                is_amendment=True, clause_ref=ref, text=text,
                page_start=segment["page_start"], page_end=segment["page_end"],
                rule_number=None, rule_heading=None,
                amends_rules=[t for t in targets if t not in anchors],
                amends_document_ids=list(info.amends_document_ids),
                introduces_schedules=list(segment["introduces"]) if part == 0 else [],
                amendment_operations=list(operations) if part == 0 else [],
            ))
    return clauses


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------
def parse_document(
    info: DocumentInfo, pages: list[PageText], max_chars: int = 1200
) -> list[Clause]:
    """Parse cleaned pages of one document into clauses (original rules or amendment)."""
    if info.is_amendment:
        return _parse_amendment(info, pages, max_chars)
    return _parse_original(info, pages, max_chars)
