"""Step 1 of ingestion: read a regulation PDF with PyMuPDF.

This module only deals with *getting text and metadata out of a PDF*.
Cleaning is done in ``text_cleaner.py`` and structure detection (rules,
sub-rules, clauses) in ``clause_parser.py``.
"""
from __future__ import annotations

import datetime as dt
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf  # PyMuPDF (import name "pymupdf" needs version >= 1.24.3)

from src.schemas import DocumentInfo


class PDFExtractionError(Exception):
    """Raised when a PDF cannot be read or contains no extractable text."""


@dataclass
class PageText:
    """Text of a single PDF page. ``page_number`` is 1-based (as printed by viewers)."""

    page_number: int
    text: str


_MONTHS = {
    name: index
    for index, name in enumerate(
        ["january", "february", "march", "april", "may", "june", "july",
         "august", "september", "october", "november", "december"],
        start=1,
    )
}
_DATE_RE = re.compile(
    r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(" + "|".join(_MONTHS) + r")[,]?\s+(\d{4})\b",
    re.IGNORECASE,
)
# Matches titles such as "... Rules, 2022" or "... (Amendment) Rules, 2023".
_TITLE_RE = re.compile(r"\bRules?,?\s+(\d{4})\b", re.IGNORECASE)
# "... These rules may be called the E-Waste (Management) Rules, 2022."
_SHORT_TITLE_RE = re.compile(
    r"may be (?:called|cited as)(?: the)?\s+(.{5,160}?\b(?:Rules|Regulations|Order|Act),?\s*\d{4})",
    re.IGNORECASE,
)
_TITLE_LINE_RE = re.compile(r"\b(?:Rules|Regulations),?\s*\d{4}\s*$", re.IGNORECASE)
_NEW_DELHI_DATE_RE = re.compile(
    r"New Delhi,?\s+the\s+(\d{1,2})(?:st|nd|rd|th)?\s+(" + "|".join(_MONTHS) + r")[,]?\s+(\d{4})\b",
    re.IGNORECASE,
)


def make_doc_id(file_name: str) -> str:
    """Turn a file name into a stable identifier: ``My File (1).pdf`` -> ``my_file_1``."""
    stem = Path(file_name).stem.lower()
    return re.sub(r"[^a-z0-9]+", "_", stem).strip("_") or "document"


def extract_pages(pdf_path: str | Path) -> list[PageText]:
    """Return the raw text of every page.

    Raises:
        PDFExtractionError: file missing, not a PDF, encrypted, corrupt, or
            without a text layer (scanned PDFs would need OCR, which this
            prototype does not implement).
    """
    path = Path(pdf_path)
    if not path.is_file():
        raise PDFExtractionError(f"PDF not found: {path}")
    if path.suffix.lower() != ".pdf":
        raise PDFExtractionError(f"Not a PDF file: {path.name}")

    try:
        with pymupdf.open(path) as pdf:
            if pdf.needs_pass:
                raise PDFExtractionError(f"PDF is password protected: {path.name}")
            # sort=True returns text blocks in natural reading order.
            pages = [
                PageText(page_number=index, text=page.get_text("text", sort=True))
                for index, page in enumerate(pdf, start=1)
            ]
    except PDFExtractionError:
        raise
    except Exception as exc:  # PyMuPDF raises several different exception types
        raise PDFExtractionError(f"Could not read {path.name}: {exc}") from exc

    if not any(page.text.strip() for page in pages):
        raise PDFExtractionError(
            f"{path.name} has no extractable text (it may be a scanned image). "
            "OCR is not implemented in this prototype."
        )
    return pages


def _flat_text(pages: list[PageText], max_lines: int = 400) -> str:
    """First ``max_lines`` non-empty lines of the (cleaned) document, joined with spaces.

    Joining lines matters: official titles are often wrapped over two lines.
    Scanning the whole start of the document (not just page 1-2) matters too:
    in bilingual Gazette PDFs the English text starts only after the Hindi half.
    """
    lines: list[str] = []
    for page in pages:
        for line in page.text.splitlines():
            if line.strip():
                lines.append(line.strip())
                if len(lines) >= max_lines:
                    return " ".join(lines)
    return " ".join(lines)


def detect_title(pages: list[PageText]) -> str | None:
    """Find the official short title of the document.

    Indian rules state their own name in rule 1: "These rules may be called the
    E-Waste (Management) Rules, 2022." That sentence is the most reliable source.
    Fallback: a short line that itself ends with "... Rules, 2022".
    """
    flat = _flat_text(pages)
    match = _SHORT_TITLE_RE.search(flat)
    if match:
        return re.sub(r"\s+", " ", match.group(1)).strip()
    seen = 0
    for page in pages:
        for line in page.text.splitlines():
            line = line.strip()
            if not line:
                continue
            seen += 1
            if seen > 80:
                return None
            if len(line) <= 120 and _TITLE_LINE_RE.search(line):
                return line
    return None


def detect_date(pages: list[PageText]) -> str | None:
    """Return the notification date as ISO text.

    A Gazette notification states its date as "New Delhi, the 8th March, 2024".
    That is preferred, because other dates (the principal rules' date in a footnote,
    the draft notification date) can appear in the same text.
    """
    flat = _flat_text(pages)
    match = _NEW_DELHI_DATE_RE.search(flat) or _DATE_RE.search(flat)
    if not match:
        return None
    day, month_name, year = match.groups()
    try:
        return dt.date(int(year), _MONTHS[month_name.lower()], int(day)).isoformat()
    except ValueError:
        return None


def load_manifest(manifest_path: str | Path) -> dict[str, dict[str, Any]]:
    """Load the optional metadata manifest, keyed by lower-cased PDF file name.

    The manifest lets you state the document name, year, and which documents an
    amendment modifies, instead of relying on automatic detection.
    A missing manifest is fine (returns ``{}``); a corrupt one raises an error.
    """
    path = Path(manifest_path)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PDFExtractionError(f"Manifest {path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise PDFExtractionError(f"Manifest {path} must be a JSON object.")
    return {
        key.lower(): value
        for key, value in data.items()
        if isinstance(value, dict) and not key.startswith("_")
    }


def build_document_info(
    pdf_path: str | Path,
    pages: list[PageText],
    manifest_entry: dict[str, Any] | None = None,
) -> DocumentInfo:
    """Combine manifest values (preferred) with automatic detection (fallback)."""
    path = Path(pdf_path)
    entry = manifest_entry or {}

    name = entry.get("document_name") or detect_title(pages) or path.stem.replace("_", " ")
    date = entry.get("document_date") or detect_date(pages)

    year: int | None = entry.get("document_year")
    if year is None and date:
        year = int(date[:4])
    if year is None:
        title_match = _TITLE_RE.search(name)
        year = int(title_match.group(1)) if title_match else None

    if "is_amendment" in entry:
        is_amendment = bool(entry["is_amendment"])
    else:
        is_amendment = bool(re.search(r"amendment", f"{name} {path.stem}", re.IGNORECASE))

    return DocumentInfo(
        doc_id=make_doc_id(path.name),
        document_name=name.strip(),
        file_name=path.name,
        document_date=date,
        document_year=year,
        is_amendment=is_amendment,
        amends_document_ids=list(entry.get("amends_document_ids", [])),
        num_pages=len(pages),
    )
