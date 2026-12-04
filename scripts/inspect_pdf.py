"""Phase 2 helper: see exactly what happens to one PDF, page by page.

Usage (from the GraphFuse folder):
    python scripts/inspect_pdf.py data/raw/ewaste_rules_2022.pdf
    python scripts/inspect_pdf.py data/raw/ewaste_rules_2022.pdf --pages 21-23

It prints a short summary and writes a UTF-8 text report to
data/processed/inspect_<document>.txt showing, for every page, the RAW text that PyMuPDF
extracted and the CLEANED text that the parser receives. Open the report in Notepad or
VS Code (not in the console: Windows consoles often cannot display Hindi).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import settings  # noqa: E402
from src.ingestion.clause_parser import find_rule_number_gaps, parse_document  # noqa: E402
from src.ingestion.pdf_extractor import (  # noqa: E402
    PDFExtractionError, build_document_info, extract_pages, load_manifest, make_doc_id,
)
from src.ingestion.text_cleaner import (  # noqa: E402
    classify_pages, clean_pages, extract_notification_footer, find_dropped_latin_lines,
    find_english_counterpart, first_english_page, is_boilerplate_line, is_hindi_line,
    is_year_echo_fragment,
)


def footer_report_lines(footer) -> list[str]:
    """Report-file section for the notification footer (metadata, never part of a clause)."""
    title = f"{'=' * 20} NOTIFICATION FOOTER (metadata, kept out of clause text) {'=' * 20}"
    if footer is None:
        return [title, "No '[F. No. ...]' footer found.", ""]
    return [title,
            f"File number : {footer.file_number}",
            f"Signatory   : {footer.signatory or 'not found'}",
            f"Designation : {footer.designation or 'not found'}",
            f"PDF page    : {footer.page_number}", ""]


def parse_page_range(text: str | None, total: int) -> set[int]:
    if not text:
        return set(range(1, total + 1))
    first, _, last = text.partition("-")
    return set(range(int(first), int(last or first) + 1))


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect PDF extraction and cleaning page by page.")
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--pages", help="page or range to write to the report, e.g. 5 or 21-23 (default: all)")
    args = parser.parse_args()

    try:
        raw_pages = extract_pages(args.pdf)
    except PDFExtractionError as exc:
        print(f"[ERROR] {exc}")
        return 1

    cleaned_pages = clean_pages(raw_pages)
    languages = classify_pages(raw_pages)
    manifest = load_manifest(settings.manifest_path)
    info = build_document_info(args.pdf, cleaned_pages, manifest.get(args.pdf.name.lower()))
    clauses = parse_document(info, cleaned_pages, settings.chunk_max_chars)
    wanted = parse_page_range(args.pages, len(raw_pages))

    print(f"File            : {args.pdf.name}  (doc_id = {make_doc_id(args.pdf.name)})")
    print(f"PDF pages       : {len(raw_pages)}")
    print(f"Detected title  : {info.document_name}")
    print(f"Detected date   : {info.document_date}   year: {info.document_year}")
    print(f"Amendment?      : {info.is_amendment}   amends: {info.amends_document_ids or 'not set'}")
    print(f"Clauses parsed  : {len(clauses)}")
    english_pages = [p for p, lang in zip(raw_pages, languages) if lang.label in ("english", "mixed")]
    footer = extract_notification_footer(raw_pages)
    if footer:
        print(f"Footer          : F. No. {footer.file_number} | signatory: {footer.signatory or 'not found'}"
              f" ({footer.designation or '-'}) | PDF page {footer.page_number}  (kept out of clause text)")
    else:
        print("Footer          : no '[F. No. ...]' footer found")
    english_start = first_english_page(languages)
    print(f"English starts  : PDF page {english_start if english_start else 'not found'}")
    print(f"Page sections   : " + ", ".join(
        f"{label} {sum(l.label == label for l in languages)}" for label in ("hindi", "english", "mixed", "empty")))
    print()
    print("page | section | hindi share | raw lines | hindi removed | header/footer removed | lines kept")
    report_lines: list[str] = footer_report_lines(footer)
    for raw, cleaned, language in zip(raw_pages, cleaned_pages, languages):
        raw_lines = [ln for ln in raw.text.splitlines() if ln.strip()]
        hindi = sum(is_hindi_line(ln) for ln in raw_lines)
        boiler = sum((not is_hindi_line(ln)) and is_boilerplate_line(ln) for ln in raw_lines)
        kept = len([ln for ln in cleaned.text.splitlines() if ln.strip()])
        print(f"{raw.page_number:4} | {language.label:7} | {language.hindi_share:11.3f} | {len(raw_lines):9} | "
              f"{hindi:13} | {boiler:21} | {kept:10}")
        if raw.page_number in wanted:
            report_lines += [f"{'=' * 20} PDF page {raw.page_number} - RAW {'=' * 20}", raw.text,
                             f"{'=' * 20} PDF page {raw.page_number} - CLEANED {'=' * 20}", cleaned.text, ""]
            dropped = find_dropped_latin_lines(raw.text, language.label)
            if dropped:     # audit trail: Latin/numeric lines that did not survive, each checked against English
                audited = []
                for line in dropped:
                    found = find_english_counterpart(line, english_pages)
                    if found:
                        note = f"[English counterpart on PDF page {found[0]}: {found[1][:90]}]"
                    elif is_year_echo_fragment(line):
                        note = "[repeated-year piece of a Hindi citation; carries no unique value - check the English citation]"
                    else:
                        note = "[NO ENGLISH COUNTERPART FOUND - REVIEW THIS LINE]"
                    audited.append(f"{line}    {note}")
                    if not found and not is_year_echo_fragment(line):
                        print(f"[WARNING] page {raw.page_number}: dropped line has no English counterpart: {line[:70]}")
                report_lines += [f"{'=' * 20} PDF page {raw.page_number} - DROPPED LATIN/NUMERIC LINES "
                                 f"(section: {language.label}) {'=' * 20}", *audited, ""]
    for warning in find_rule_number_gaps(clauses):
        print(f"[WARNING] {warning}")

    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    report_path = settings.processed_dir / f"inspect_{make_doc_id(args.pdf.name)}.txt"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"\nFull RAW vs CLEANED report written to: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
