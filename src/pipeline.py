"""Glue code shared by the scripts and the Streamlit app.

Keeping the end-to-end steps here means the command-line scripts and the web
app run exactly the same code (no duplicate implementations).
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from config.settings import Settings, settings as default_settings
from src.ingestion.clause_parser import find_rule_number_gaps, parse_document
from src.ingestion.pdf_extractor import (
    PDFExtractionError, build_document_info, extract_pages, load_manifest,
)
from src.ingestion.text_cleaner import clean_pages
from src.knowledge_graph.graph_builder import build_knowledge_graph, graph_stats, load_graph, save_graph
from src.retrieval.bm25_search import BM25Index
from src.retrieval.embedding_model import EmbeddingModel
from src.retrieval.hybrid_search import HybridRetriever
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.vector_search import VectorStore
from src.schemas import Clause, DocumentInfo


@dataclass
class IngestionReport:
    documents: list[DocumentInfo] = field(default_factory=list)
    clauses: list[Clause] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)   # file name -> error message


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------
def ingest_documents(raw_dir: Path | None = None, manifest_path: Path | None = None,
                     config: Settings | None = None) -> IngestionReport:
    """Read every PDF in ``raw_dir`` and parse it into clauses. One bad file never stops the rest."""
    cfg = config or default_settings
    raw_dir = Path(raw_dir or cfg.raw_dir)
    report = IngestionReport()
    manifest = load_manifest(manifest_path or cfg.manifest_path)

    pdf_files = sorted(raw_dir.glob("*.pdf"))
    if not pdf_files:
        report.warnings.append(f"No PDF files found in {raw_dir}. Add regulation PDFs first.")
        return report

    for pdf_path in pdf_files:
        try:
            pages = clean_pages(extract_pages(pdf_path))
            info = build_document_info(pdf_path, pages, manifest.get(pdf_path.name.lower()))
            clauses = parse_document(info, pages, cfg.chunk_max_chars)
        except PDFExtractionError as exc:
            report.errors[pdf_path.name] = str(exc)
            continue
        info.num_clauses = len(clauses)
        if not clauses:
            report.warnings.append(f"{pdf_path.name}: no clauses detected - check the PDF layout.")
        elif not info.is_amendment:
            n_rules = len({c.rule_number for c in clauses if c.rule_number
                           and not c.rule_number.startswith(("Schedule", "Preamble"))})
            if n_rules < 3:
                report.warnings.append(
                    f"{pdf_path.name}: only {n_rules} numbered rule(s) detected. If this is an "
                    "amendment, set is_amendment=true in the manifest; otherwise check the layout."
                )
        if info.document_year is None:
            report.warnings.append(f"{pdf_path.name}: year not detected; add it to the manifest.")
        report.documents.append(info)
        report.clauses.extend(clauses)

    report.warnings.extend(find_rule_number_gaps(report.clauses))
    existing_ids = [c.clause_id for c in report.clauses]
    if len(existing_ids) != len(set(existing_ids)):
        report.warnings.append("Duplicate clause ids detected; check for duplicate file names.")
    return report


def save_processed(report: IngestionReport, config: Settings | None = None) -> None:
    """Write documents.json and clauses.json (the structured, human-checkable data)."""
    cfg = config or default_settings
    cfg.processed_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    cfg.documents_path.write_text(json.dumps(
        {"generated_at": stamp, "documents": [d.to_dict() for d in report.documents]},
        indent=2), encoding="utf-8")
    cfg.clauses_path.write_text(json.dumps(
        {"generated_at": stamp, "clauses": [c.to_dict() for c in report.clauses]},
        indent=2), encoding="utf-8")
    write_review_csv(report.clauses, cfg.processed_dir / "clauses_review.csv")


def write_review_csv(clauses: list[Clause], path: Path) -> None:
    """Write a spreadsheet-friendly table for checking the parsed clauses against the PDF.

    Saved as UTF-8 with a byte-order mark so Excel on Windows shows all characters correctly.
    """
    with Path(path).open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["document", "doc_id", "clause_ref", "rule_heading", "pdf_pages",
                         "characters", "amends_rules", "schedule", "amendment_item",
                         "amendment_operations", "text"])
        for clause in clauses:
            writer.writerow([clause.document_name, clause.doc_id, clause.clause_ref,
                             clause.rule_heading or "", clause.page_label(), len(clause.text),
                             " ".join(clause.amends_rules), clause.schedule or "",
                             clause.amendment_item or "",
                             " | ".join(op.describe() for op in clause.amendment_operations),
                             clause.text])


def load_clauses(config: Settings | None = None) -> list[Clause]:
    cfg = config or default_settings
    if not cfg.clauses_path.is_file():
        raise FileNotFoundError(
            f"{cfg.clauses_path} not found. Run scripts/ingest_documents.py first."
        )
    data = json.loads(cfg.clauses_path.read_text(encoding="utf-8"))
    return [Clause.from_dict(item) for item in data["clauses"]]


def load_documents(config: Settings | None = None) -> list[DocumentInfo]:
    cfg = config or default_settings
    if not cfg.documents_path.is_file():
        return []
    data = json.loads(cfg.documents_path.read_text(encoding="utf-8"))
    return [DocumentInfo.from_dict(item) for item in data["documents"]]


# ---------------------------------------------------------------------------
# Indexes
# ---------------------------------------------------------------------------
def build_vector_index(clauses: list[Clause], config: Settings | None = None,
                       embedder: EmbeddingModel | None = None) -> int:
    cfg = config or default_settings
    store = VectorStore(cfg.vector_db_dir, embedder or EmbeddingModel())
    return store.index_clauses(clauses)


def build_graph_artifacts(clauses: list[Clause], config: Settings | None = None) -> dict:
    """Build the knowledge graph, save it as JSON, and return its statistics."""
    cfg = config or default_settings
    graph = build_knowledge_graph(clauses)
    save_graph(graph, cfg.graph_path)
    return graph_stats(graph)


def create_retriever(config: Settings | None = None, embedder: EmbeddingModel | None = None,
                     reranker: CrossEncoderReranker | None = None) -> HybridRetriever:
    """Load everything needed for retrieval from the saved artifacts.

    Raises:
        FileNotFoundError: clauses.json is missing (run ingestion first).
        RuntimeError: the vector index does not match clauses.json (rebuild it).
    """
    cfg = config or default_settings
    clauses = load_clauses(cfg)
    store = VectorStore(cfg.vector_db_dir, embedder or EmbeddingModel())
    if store.count() != len(clauses):
        raise RuntimeError(
            f"Vector index has {store.count()} clauses but clauses.json has {len(clauses)}. "
            "Re-run scripts/ingest_documents.py to rebuild the index."
        )
    graph = load_graph(cfg.graph_path) if cfg.graph_path.is_file() else None
    return HybridRetriever(
        clauses=clauses, vector_store=store, bm25_index=BM25Index(clauses),
        graph=graph, reranker=reranker or CrossEncoderReranker(), config=cfg,
    )
