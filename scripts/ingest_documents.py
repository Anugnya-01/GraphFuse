"""Step 1: ingest PDFs -> structured clauses -> vector index.

Usage (from the GraphFuse folder):
    python scripts/ingest_documents.py
    python scripts/ingest_documents.py --skip-vector-index   # parse only, no embeddings
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import settings  # noqa: E402
from src.pipeline import build_vector_index, ingest_documents, save_processed  # noqa: E402
from src.retrieval.embedding_model import EmbeddingModelError  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest regulation PDFs from data/raw.")
    parser.add_argument("--skip-vector-index", action="store_true",
                        help="only parse PDFs and write JSON (no embeddings / ChromaDB)")
    args = parser.parse_args()

    report = ingest_documents()
    for file_name, message in report.errors.items():
        print(f"[ERROR]   {file_name}: {message}")
    for warning in report.warnings:
        print(f"[WARNING] {warning}")
    if not report.clauses:
        print("Nothing to save. Put PDFs in data/raw/ and try again.")
        return 1

    save_processed(report)
    for doc in report.documents:
        kind = "amendment" if doc.is_amendment else "original"
        print(f"[OK] {doc.file_name}: {doc.num_pages} pages, {doc.num_clauses} clauses "
              f"({kind}, year={doc.document_year})")
    print(f"Saved {len(report.clauses)} clauses to {settings.clauses_path}")

    if args.skip_vector_index:
        print("Skipped vector index (--skip-vector-index).")
        return 0
    try:
        print("Building vector index (first run downloads the embedding model)...")
        count = build_vector_index(report.clauses)
    except EmbeddingModelError as exc:
        print(f"[ERROR] {exc}")
        return 2
    print(f"Indexed {count} clauses in {settings.vector_db_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
