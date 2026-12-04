"""Central configuration for GraphFuse.

Every path, model name and tunable number lives here so that no other module
needs hard-coded values. Secrets (the Groq API key) are read from environment
variables, optionally loaded from a local ``.env`` file. They are never stored
in the source code.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load variables from GraphFuse/.env if the file exists (does nothing otherwise).
# Load variables from GraphFuse/.env if the file exists (does nothing otherwise).
load_dotenv(PROJECT_ROOT / ".env")


def get_config_value(name: str, default: str = "") -> str:
    value = os.getenv(name)
    if value:
        return value

    try:
        import streamlit as st
        return str(st.secrets.get(name, default))
    except Exception:
        return default

@dataclass(frozen=True)
class Settings:
    """Immutable bundle of all configuration values."""

    # ---- Folders -------------------------------------------------------
    project_root: Path = PROJECT_ROOT
    raw_dir: Path = PROJECT_ROOT / "data" / "raw"
    processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    evaluation_dir: Path = PROJECT_ROOT / "data" / "evaluation"
    vector_db_dir: Path = PROJECT_ROOT / "artifacts" / "vector_db"
    graph_dir: Path = PROJECT_ROOT / "artifacts" / "graphs"

    # ---- Models --------------------------------------------------------
    embedding_model_name: str = os.getenv(
        "GRAPHFUSE_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    # Some embedding models (e.g. BGE) want a prefix on queries. Empty = none.
    embedding_query_prefix: str = os.getenv("GRAPHFUSE_QUERY_PREFIX", "")
    reranker_model_name: str = os.getenv(
        "GRAPHFUSE_RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )

    # ---- Groq (LLM) ----------------------------------------------------
    groq_api_key: str = get_config_value("GROQ_API_KEY")
    groq_model: str = get_config_value(
        "GROQ_MODEL", "llama-3.3-70b-versatile"
    )

    # ---- Retrieval parameters (simple defaults, NOT tuned) ---------------
    candidate_k: int = 20        # candidates fetched from each retriever
    rrf_k: int = 60              # constant in Reciprocal Rank Fusion
    context_top_k: int = 8       # clauses passed to the LLM / shown in the UI
    metric_k: int = 5            # cut-off for Recall@k and nDCG@k
    graph_seed_k: int = 5        # top fused results used as graph-expansion seeds
    graph_max_hops: int = 2
    graph_max_added: int = 8     # max clauses added by graph/amendment expansion
    graph_hub_fraction: float = 0.4  # entities in > 40% of clauses are "hubs"
    chunk_max_chars: int = 1200  # max size of schedule / amendment chunks

    # ---- Reranker query handling ---------------------------------------
    # False = the cross-encoder sees the question exactly as asked (original behaviour).
    # True  = a leading "Under <document name>," framing phrase is dropped for cross-encoder scoring ONLY
    #         (vector, BM25, graph and answer generation always use the original question). Off until evaluated.
    rerank_query_normalisation: bool = True

    # ---- Derived file locations ----------------------------------------
    @property
    def clauses_path(self) -> Path:
        return self.processed_dir / "clauses.json"

    @property
    def documents_path(self) -> Path:
        return self.processed_dir / "documents.json"

    @property
    def manifest_path(self) -> Path:
        return self.raw_dir / "documents_manifest.json"

    @property
    def graph_path(self) -> Path:
        return self.graph_dir / "knowledge_graph.json"

    @property
    def graph_html_path(self) -> Path:
        return self.graph_dir / "knowledge_graph.html"

    @property
    def evaluation_questions_path(self) -> Path:
        return self.evaluation_dir / "evaluation_questions.json"

    @property
    def evaluation_results_dir(self) -> Path:
        return self.evaluation_dir / "results"


settings = Settings()