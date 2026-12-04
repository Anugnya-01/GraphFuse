"""GraphFuse - Streamlit dashboard.

Run with:  streamlit run app.py
Heavy models (embeddings, cross-encoder) load only when you first ask a question,
so the page itself opens instantly.
"""
from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

from config.settings import settings
from src.evaluation import metrics
from src.evaluation.experiment_runner import (
    EXPERIMENTS, NoVerifiedQuestionsError, latest_results_folder, load_evaluation_questions,
    run_all_experiments, save_results,
)
from src.generation.answer_generator import AnswerGenerator, MissingAPIKeyError, assess_evidence
from src.knowledge_graph.graph_builder import graph_stats, load_graph
from src.knowledge_graph.graph_visualizer import VIEWS, build_view_graph, render_pyvis_html
from src.pipeline import (
    build_graph_artifacts, build_vector_index, create_retriever, ingest_documents, load_clauses,
    load_documents, save_processed,
)
from src.retrieval.embedding_model import EmbeddingModel, EmbeddingModelError
from src.retrieval.hybrid_search import DEFAULT_MODE, MODE_PRESETS
from src.retrieval.reranker import RerankerError

st.set_page_config(page_title="GraphFuse", page_icon="📜", layout="wide")

MODE_LABELS = {
    "vector": "1 - Vector only",
    "bm25": "2 - BM25 only",
    "hybrid": "3 - Hybrid (Vector + BM25)",
    "hybrid_amendment": "4 - Hybrid + amendment linking",
    "hybrid_graph": "5 - Hybrid + graph expansion",
    "hybrid_graph_amendment": "6 - Hybrid + graph + amendment linking",
    "hybrid_graph_amendment_rerank": "7 - Full GraphFuse (graph + amendment + rerank)",
    "hybrid_rerank": "8 - Hybrid + reranker (no graph or amendment)",
}


# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------
def _artifact_version() -> str:
    """Changes whenever ingestion or the graph is rebuilt, so cached objects refresh."""
    parts = []
    for path in (settings.clauses_path, settings.graph_path):
        parts.append(str(path.stat().st_mtime_ns) if path.exists() else "none")
    return "-".join(parts)


@st.cache_resource(show_spinner="Loading models and indexes (first run downloads models)...")
def get_retriever(version: str):
    return create_retriever()


@st.cache_data(show_spinner=False)
def get_graph(version: str):
    return load_graph(settings.graph_path)


def update_manifest(entries: dict[str, dict]) -> None:
    settings.raw_dir.mkdir(parents=True, exist_ok=True)
    existing = {}
    if settings.manifest_path.exists():
        existing = json.loads(settings.manifest_path.read_text(encoding="utf-8"))
    existing.update(entries)
    settings.manifest_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")


def artifacts_ready() -> tuple[bool, bool]:
    return settings.clauses_path.exists(), settings.graph_path.exists()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("📜 GraphFuse")
st.sidebar.caption("Amendment-aware hybrid retrieval + knowledge graph for Indian environmental regulations")
clauses_ready, graph_ready = artifacts_ready()
st.write("DEBUG - Streamlit secret available:", bool(st.secrets.get("GROQ_API_KEY", "")))
st.write("DEBUG - Settings key available:", bool(settings.groq_api_key))
st.sidebar.divider()
mode = st.sidebar.selectbox("Retrieval configuration", list(MODE_PRESETS),
                            index=list(MODE_PRESETS).index(DEFAULT_MODE), format_func=MODE_LABELS.get)
top_k = st.sidebar.slider("Clauses to retrieve", 3, 15, settings.context_top_k)
documents = load_documents()
years = sorted({d.document_year for d in documents if d.document_year})
as_of_year = None
if years:
    choice = st.sidebar.selectbox("Rules in force as of (year)", ["Latest"] + years)
    as_of_year = None if choice == "Latest" else int(choice)
generate = st.sidebar.checkbox("Generate answer with Groq", value=bool(settings.groq_api_key))
st.sidebar.warning(
    "Answers are generated from retrieved text and can still contain mistakes. "
    "Always verify against the official regulation. This tool is not legal advice."
)

tab_ask, tab_docs, tab_graph, tab_eval = st.tabs(
    ["💬 Ask", "📄 Documents", "🕸️ Knowledge graph", "📊 Research evaluation"])

# ---------------------------------------------------------------------------
# Tab: Ask
# ---------------------------------------------------------------------------
with tab_ask:
    st.subheader("Ask a question about the loaded regulations")
    question = st.text_area(
        "Question", height=90,
        placeholder="e.g. What are the responsibilities of producers under the E-Waste Management Rules, 2022?")
    if st.button("Search", type="primary"):
        if not clauses_ready:
            st.error("No processed documents yet. Open the Documents tab, upload PDFs and process them.")
        elif not question.strip():
            st.warning("Please type a question.")
        else:
            try:
                retriever = get_retriever(_artifact_version())
                with st.spinner("Retrieving evidence..."):
                    output = retriever.retrieve(question, mode=mode, top_k=top_k, as_of_year=as_of_year)
            except (FileNotFoundError, RuntimeError, ValueError, EmbeddingModelError, RerankerError) as exc:
                st.error(str(exc))
                st.stop()
            st.session_state["last_output"] = output
            st.session_state["last_question"] = question
            st.session_state["last_answer"] = None
            if generate:
                try:
                    with st.spinner("Generating answer from the retrieved evidence..."):
                        st.session_state["last_answer"] = AnswerGenerator().generate(question, output.results)
                except MissingAPIKeyError as exc:
                    st.warning(f"{exc} Showing retrieved evidence only.")

    output = st.session_state.get("last_output")
    if output is not None:
        answer = st.session_state.get("last_answer")
        assessment = assess_evidence(output.results)
        left, right = st.columns([3, 2])

        with left:
            st.markdown("### Answer")
            if answer is None:
                st.info("Answer generation is off or unavailable; see the retrieved clauses below.")
            elif answer.error:
                st.error(answer.error)
            else:
                if answer.insufficient_evidence:
                    st.warning("The system reports that the retrieved evidence is insufficient.")
                st.markdown(answer.answer)
                if answer.invalid_citations:
                    st.error(f"The answer cites evidence that does not exist: {answer.invalid_citations}. "
                             "Do not trust those statements.")
                if answer.unverified_rule_mentions:
                    st.error(f"The answer mentions rule(s) {answer.unverified_rule_mentions} that appear "
                             "nowhere in the retrieved evidence. Verify them manually.")
                st.caption(f"Model: {answer.model} · generation time {answer.latency_seconds:.2f}s")

        with right:
            st.markdown("### Evidence strength")
            icon = {"none": "⚪", "low": "🔴", "medium": "🟠", "high": "🟢"}[assessment.level]
            st.metric("Level (rule-based, not a probability)", f"{icon} {assessment.level}")
            for reason in assessment.reasons:
                st.write(f"- {reason}")
            st.markdown("**Latency by stage (s)**")
            st.dataframe(pd.DataFrame({"stage": list(output.timings), "seconds":
                                       [round(v, 4) for v in output.timings.values()]}),
                         hide_index=True)
            if output.query_entities:
                st.write("Entities found in the question: " + ", ".join(output.query_entities))
            for warning in output.warnings:
                st.warning(warning)

        st.markdown("### Retrieved clauses")
        cited = set(answer.cited_clause_ids) if answer else set()
        for position, result in enumerate(output.results, start=1):
            clause = result.clause
            flag = " ✅ cited" if clause.clause_id in cited else ""
            with st.expander(f"[E{position}] {clause.citation()}{flag}", expanded=position <= 3):
                st.write(clause.text)
                st.caption(
                    f"Found by: {', '.join(result.sources)} · score {result.score:.4f} · "
                    f"{'Amendment' if clause.is_amendment else 'Original rules'} · "
                    f"year {clause.document_year or 'unknown'}")
                for note in result.notes:
                    st.info(note)
                st.json(result.component_scores, expanded=False)

        if graph_ready:
            with st.expander("Show these clauses in the knowledge graph"):
                graph = get_graph(_artifact_version())
                view = build_view_graph(graph, "evidence", [r.clause.clause_id for r in output.results])
                components.html(render_pyvis_html(view, [r.clause.clause_id for r in output.results], 500),
                                height=520, scrolling=True)

# ---------------------------------------------------------------------------
# Tab: Documents
# ---------------------------------------------------------------------------
with tab_docs:
    st.subheader("Upload and process regulation PDFs")
    st.caption("Use official, text-based PDFs (scanned images are not supported). "
               "Tell GraphFuse which files are amendments and what they amend.")
    uploads = st.file_uploader("Regulation PDFs", type=["pdf"], accept_multiple_files=True)
    known_doc_ids = [d.doc_id for d in documents]
    pending: dict[str, dict] = {}
    for upload in uploads or []:
        with st.expander(f"Metadata for {upload.name}", expanded=True):
            name = st.text_input("Document name (optional, auto-detected if empty)", key=f"name_{upload.name}")
            year = st.number_input("Year (0 = auto-detect)", 0, 2100, 0, key=f"year_{upload.name}")
            is_amendment = st.checkbox("This file is an amendment", key=f"amend_{upload.name}")
            amends = st.multiselect("Documents it amends", known_doc_ids, key=f"amends_{upload.name}",
                                    disabled=not is_amendment)
            entry: dict = {"is_amendment": is_amendment}
            if name.strip():
                entry["document_name"] = name.strip()
            if year:
                entry["document_year"] = int(year)
            if is_amendment and amends:
                entry["amends_document_ids"] = amends
            pending[upload.name] = entry

    if uploads and st.button("Save uploaded files"):
        settings.raw_dir.mkdir(parents=True, exist_ok=True)
        for upload in uploads:
            (settings.raw_dir / upload.name).write_bytes(upload.getbuffer())
        update_manifest(pending)
        st.success(f"Saved {len(uploads)} file(s) to data/raw. Now click 'Process documents'.")

    raw_files = sorted(p.name for p in settings.raw_dir.glob("*.pdf")) if settings.raw_dir.exists() else []
    st.write(f"PDFs in data/raw: {', '.join(raw_files) if raw_files else 'none'}")

    if st.button("Process documents (parse, index, build graph)", type="primary", disabled=not raw_files):
        with st.status("Processing...", expanded=True) as status:
            report = ingest_documents()
            for file_name, message in report.errors.items():
                st.error(f"{file_name}: {message}")
            for warning in report.warnings:
                st.warning(warning)
            if report.clauses:
                save_processed(report)
                st.write(f"Parsed {len(report.clauses)} clauses from {len(report.documents)} document(s).")
                try:
                    st.write("Building vector index (first run downloads the embedding model)...")
                    build_vector_index(report.clauses, embedder=EmbeddingModel())
                    st.write("Building knowledge graph...")
                    stats = build_graph_artifacts(report.clauses)
                    get_retriever.clear()
                    get_graph.clear()
                    status.update(label="Done", state="complete")
                    st.json(stats, expanded=False)
                except EmbeddingModelError as exc:
                    status.update(label="Embedding model unavailable", state="error")
                    st.error(str(exc))
            else:
                status.update(label="Nothing processed", state="error")

    documents = load_documents()
    if documents:
        st.markdown("#### Processed documents")
        st.dataframe(pd.DataFrame([d.to_dict() for d in documents]), hide_index=True)
        with st.expander("Inspect parsed clauses (check these against the PDF!)"):
            try:
                frame = pd.DataFrame([c.to_dict() for c in load_clauses()])
                st.dataframe(frame[["document_name", "clause_ref", "page_start", "page_end", "text"]],
                             hide_index=True)
            except FileNotFoundError:
                pass

# ---------------------------------------------------------------------------
# Tab: Knowledge graph
# ---------------------------------------------------------------------------
with tab_graph:
    st.subheader("Knowledge graph")
    if not graph_ready:
        st.info("The knowledge graph has not been built yet. Process documents first.")
    else:
        graph = get_graph(_artifact_version())
        st.json(graph_stats(graph), expanded=False)
        view_name = st.radio("View", [v for v in VIEWS if v != "evidence"], horizontal=True)
        max_nodes = st.slider("Maximum nodes drawn", 20, 400, 150)
        view_graph = build_view_graph(graph, view_name, max_nodes=max_nodes)
        components.html(render_pyvis_html(view_graph, height_px=650), height=670, scrolling=True)
        st.caption("Blue = actors, orange = authorities, green = instruments, purple = concepts, "
                   "grey squares = rules. Relation labels on entity links are heuristic hints "
                   "derived from sentence wording; the cited clauses are the real evidence.")

# ---------------------------------------------------------------------------
# Tab: Evaluation
# ---------------------------------------------------------------------------
with tab_eval:
    st.subheader("Research evaluation")
    if not clauses_ready:
        st.info("Process documents first.")
    else:
        clauses = load_clauses()
        try:
            questions, report = load_evaluation_questions(settings.evaluation_questions_path, clauses)
            st.success(f"{report.usable} of {report.total_entries} questions are verified and usable.")
            if report.skipped and report.usable < report.total_entries:
                with st.expander("Skipped entries"):
                    st.dataframe(pd.DataFrame(report.skipped, columns=["id", "reason"]), hide_index=True)
        except NoVerifiedQuestionsError as exc:
            questions = []
            st.warning(str(exc))
        except FileNotFoundError as exc:
            questions = []
            st.error(str(exc))

        if questions and st.button("Run retrieval experiments (all seven configurations)"):
            try:
                retriever = get_retriever(_artifact_version())
                with st.spinner("Running experiments..."):
                    per_question = run_all_experiments(retriever, questions, clauses)
                folder = save_results(per_question, report, with_generation=False)
                st.success(f"Saved to {folder}")
            except (RuntimeError, ValueError, EmbeddingModelError, RerankerError) as exc:
                st.error(str(exc))
            st.caption("For answer-level metrics (needs Groq) use: "
                       "python scripts/run_experiments.py --with-generation")

    folder = latest_results_folder()
    if folder is None:
        st.info("No experiment results yet. They will appear here after running the experiments.")
    else:
        st.markdown(f"#### Latest results: `{folder.name}`")
        run_info = json.loads((folder / "run_info.json").read_text(encoding="utf-8"))
        st.caption(f"{run_info['questions_used']} questions · embedding model "
                   f"{run_info['embedding_model']} · reranker {run_info['reranker_model']} · "
                   f"generation: {'yes' if run_info['with_generation'] else 'no'}")
        summary = pd.read_csv(folder / "summary.csv")
        quality = [c for c in ["recall_at_5", "mrr", "ndcg_at_5", "answer_correctness", "evidence_coverage",
                               "citation_precision", "unsupported_claim_rate"]
                   if c in summary and summary[c].notna().any()]
        st.dataframe(summary[["experiment", "n_questions"] + [c for c in metrics.METRIC_COLUMNS if c in summary]]
                     .round(3), hide_index=True)
        if quality:
            long = summary.melt(id_vars="experiment", value_vars=quality, var_name="metric", value_name="value")
            st.plotly_chart(px.bar(long, x="metric", y="value", color="experiment", barmode="group",
                                   title="Quality metrics by configuration (higher is better, except "
                                         "unsupported claim rate)"))
        latency_cols = [c for c in ["retrieval_latency_s", "total_latency_s"] if c in summary
                        and summary[c].notna().any()]
        if latency_cols:
            long = summary.melt(id_vars="experiment", value_vars=latency_cols, var_name="metric",
                                value_name="seconds")
            st.plotly_chart(px.bar(long, x="experiment", y="seconds", color="metric", barmode="group",
                                   title="Average latency per question"))
        experiment = st.selectbox("Per-question results", list(EXPERIMENTS))
        per_question_file = folder / f"per_question_{experiment}.csv"
        if per_question_file.exists():
            st.dataframe(pd.read_csv(per_question_file), hide_index=True)
