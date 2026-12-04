"""Shared pytest fixtures.

IMPORTANT: the texts below are INVENTED, clearly labelled test fixtures. They
exist only to exercise the parser and retrieval code in unit tests. They are
NOT real regulations and are never written to data/ or used in experiments.
"""
from __future__ import annotations

import json
import re
import zlib
from pathlib import Path

import numpy as np
import pymupdf
import pytest

from config.settings import Settings
from src.pipeline import ingest_documents
from src.retrieval.embedding_model import EmbeddingModel
from src.retrieval.reranker import CrossEncoderReranker

HEADER = "TEST FIXTURE HEADER - SYNTHETIC TEXT FOR UNIT TESTS ONLY"

ORIGINAL_PAGES = [
    [
        HEADER,
        "TEST FIXTURE RULES, 2099",
        "Dated the 1st January, 2099.",
        "(Not a real regulation. Invented text used only to test the parser.)",
        "In exercise of the powers conferred by the Test Act, the Test Authority",
        "makes the following rules, namely:-",
        "1. Short title and commencement.-(1) These rules may be called the Test Fixture",
        "Rules, 2099.",
        "(2) They shall come into force on the date of publication.",
        "2. Definitions.-(1) In these rules, unless the context otherwise requires,-",
        '(a) "CPCB" means the Central Pollution Control Board;',
        '(b) "producer" means any person who makes and sells devices;',
        "Page 1",
    ],
    [
        HEADER,
        '(c) "recycler" means any person who recycles waste devices.',
        "3. Duties of producer.-(1) Every producer shall register with the CPCB and obtain",
        "an EPR Certificate before sale.",
        "(2) The producer shall file an annual return with the CPCB, subject to rule 4.",
        "4. Duties of recycler.-Every recycler shall maintain records of waste processed",
        "and shall submit a compliance report to the CPCB.",
        "Page 2",
    ],
    [
        HEADER,
        "5. Penalty.-Any producer or recycler who fails to comply with rule 3 or rule 4",
        "shall be liable to pay environmental compensation.",
        "SCHEDULE I",
        "Part one of the test schedule lists invented items.",
        "Part two of the test schedule lists more invented items.",
        "Page 3",
    ],
]

AMENDMENT_PAGES = [
    [
        "TEST FIXTURE (Amendment) RULES, 2100",
        "Dated the 2nd February, 2100.",
        "(Not a real regulation. Invented text used only to test the parser.)",
        "1. (1) These rules may be called the Test Fixture (Amendment) Rules, 2100.",
        '2. In rule 3 of the principal rules, in sub-rule (2), for the words "annual',
        'return", the words "half-yearly return" shall be substituted.',
        "3. After rule 4 of the principal rules, the following rule shall be inserted,",
        "namely:-",
        '"4A. Records.-Every recycler shall keep records for the period in rule 5."',
    ],
]

ORIGINAL_FILE = "test_fixture_rules_2099.pdf"
AMENDMENT_FILE = "test_fixture_amendment_rules_2100.pdf"
ORIGINAL_DOC_ID = "test_fixture_rules_2099"
AMENDMENT_DOC_ID = "test_fixture_amendment_rules_2100"


def write_pdf(path: Path, pages: list[list[str]]) -> Path:
    """Create a small text PDF for tests (one line of text per list item)."""
    document = pymupdf.open()
    for lines in pages:
        page = document.new_page()
        y = 60
        for line in lines:
            page.insert_text((40, y), line, fontsize=8)
            y += 14
    document.save(str(path))
    document.close()
    return path


class FakeSentenceModel:
    """Deterministic bag-of-words 'embedding' so tests never download a real model."""

    DIM = 256

    def encode(self, texts, **kwargs):
        vectors = np.zeros((len(texts), self.DIM), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in re.findall(r"[a-z0-9]+", text.lower()):
                vectors[row, zlib.crc32(token.encode()) % self.DIM] += 1.0
            norm = np.linalg.norm(vectors[row])
            if norm:
                vectors[row] /= norm
        return vectors


class FakeCrossEncoder:
    """Scores a (query, passage) pair by the number of shared words."""

    def predict(self, pairs, **kwargs):
        scores = []
        for query, passage in pairs:
            q, p = set(re.findall(r"[a-z0-9]+", query.lower())), set(re.findall(r"[a-z0-9]+", passage.lower()))
            scores.append(float(len(q & p)))
        return np.array(scores)


@pytest.fixture()
def fake_embedder() -> EmbeddingModel:
    return EmbeddingModel(model_name="fake", query_prefix="", model=FakeSentenceModel())


@pytest.fixture()
def fake_reranker() -> CrossEncoderReranker:
    return CrossEncoderReranker(model_name="fake", model=FakeCrossEncoder())


@pytest.fixture()
def raw_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "raw"
    folder.mkdir()
    write_pdf(folder / ORIGINAL_FILE, ORIGINAL_PAGES)
    write_pdf(folder / AMENDMENT_FILE, AMENDMENT_PAGES)
    (folder / "documents_manifest.json").write_text(json.dumps({
        AMENDMENT_FILE: {"amends_document_ids": [ORIGINAL_DOC_ID]},
    }), encoding="utf-8")
    return folder


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    """Settings that point at temporary folders so tests never touch real data."""
    return Settings(
        raw_dir=tmp_path / "raw", processed_dir=tmp_path / "processed",
        evaluation_dir=tmp_path / "evaluation", vector_db_dir=tmp_path / "vector_db",
        graph_dir=tmp_path / "graphs",
    )


@pytest.fixture()
def ingestion_report(raw_dir: Path, test_settings: Settings):
    return ingest_documents(raw_dir=raw_dir, manifest_path=raw_dir / "documents_manifest.json",
                            config=test_settings)


@pytest.fixture()
def clauses(ingestion_report):
    return ingestion_report.clauses
