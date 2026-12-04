# GraphFuse

**An Amendment-Aware Hybrid Retrieval and Knowledge Graph Framework for Multi-Hop Environmental Regulation Understanding**

GraphFuse answers questions about Indian environmental regulations (focus: the E-Waste Management Rules, 2022 and their
amendments) using only text retrieved from the official PDFs you provide, with document / rule / clause / page citations.

> **Status: working prototype.** See "What has and has not been tested" below before relying on any result.
> The project ships **no regulation text and no evaluation results**. You supply the PDFs and the 60 verified questions.

## How it works

```
PDF -> PyMuPDF text -> cleaning -> clause parser (rules / sub-rules / clauses / amendment items) -> clauses.json
                                                                   |
        +----------------------+-----------------------------------+-------------------------+
        v                      v                                                             v
  Sentence-Transformers   BM25 index                                           spaCy + regex entity/relation
  -> ChromaDB (vector)    (rank-bm25)                                          -> NetworkX knowledge graph -> PyVis
        \                    /                                                              |
         Reciprocal Rank Fusion  ->  amendment links (+ "as of year" filter)  ->  graph expansion  ->  Cross-Encoder rerank
                                                       |
                                    top clauses -> Groq LLM (evidence-only prompt, [E#] citations) -> validated answer
```

| Experiment | Mode name | Components |
|---|---|---|
| 1 | `vector` | semantic search only |
| 2 | `bm25` | keyword search only |
| 3 | `hybrid` | vector + BM25 fused with RRF |
| 4 | `hybrid_graph_rerank` | hybrid + amendment links + knowledge-graph expansion + cross-encoder reranking |

Key design choices (all simple, explainable and **not tuned**; defaults are in `config/settings.py`):

* **Clause granularity** - one retrievable unit per sub-rule, or per lettered clause when a sub-rule has `(a)`, `(b)`...
  (the lead-in sentence is repeated so each clause stands alone). Original references such as `Rule 5(1)(a)` are kept in `clause_ref`.
* **Amendments** - amendment notifications are split into numbered items; each records the rule numbers it mentions
  (`amends_rules`). Links to original clauses come from those numbers (restricted to the documents named in the manifest's
  `amends_document_ids`). They are text-pattern links, **not legal determinations of what is currently in force**.
* **"Rules in force as of year"** - hides documents newer than the chosen year (uses `document_year`).
* **Graph expansion** - walks 2 hops from the top fused clauses through shared rules, cross-referenced rules, amendment links
  and shared *specific* entities (entities present in >40% of clauses are ignored as hubs).
* **Entity relations** - the label (e.g. `REGISTERS_WITH`) is a heuristic from trigger words in one sentence. Treat it as a hint;
  the clause attached to the edge is the evidence.
* **Answer safety** - the prompt forbids outside knowledge; with no evidence the LLM is not called; after generation the app
  flags citations to non-existent evidence and rule numbers that appear nowhere in the evidence.
* **Evidence strength** shown in the UI is a rule-based indicator (how many clauses both retrievers agree on). It is **not** a probability.

## What has and has not been tested

Tested in the development sandbox (Python 3.12.3; `pytest`: **106 passed**):

| Area | How it was verified |
|---|---|
| PDF extraction, cleaning, clause + amendment parsing | unit tests on small PDFs generated from **invented, clearly labelled test text** (`tests/conftest.py`) |
| BM25, ChromaDB indexing/search, RRF, amendment links, hybrid pipeline, reranking logic | unit tests with deterministic **fake** embedding / cross-encoder models |
| Knowledge graph build, save/load, expansion, PyVis HTML rendering | unit tests |
| Answer generation wrapper, citation checks, error handling | unit tests with a **fake** Groq client |
| Metrics (Recall@5, MRR, nDCG@5, ...) and runner safeguards | unit tests with hand-computed values |
| Streamlit app (ask flow, evaluation tab, empty state) | Streamlit `AppTest` with fakes |
| Command-line scripts | run on the fixture PDFs; error paths checked |

**NOT tested here (the sandbox had no access to Hugging Face and no Groq key):**

* the real Sentence-Transformers embedding model and the real Cross-Encoder (first run downloads them; needs internet),
* real Groq API calls (model name `llama-3.3-70b-versatile` is configurable via `GROQ_MODEL`; check Groq's current model list),
* behaviour on the **real** E-Waste Rules PDFs through PyMuPDF. The parser was adapted to the layout of the official bilingual Gazette PDFs (Hindi half first, English half after it) after reading their extracted text, but it has not been run on the PDF files themselves. After ingesting,
  **open `data/processed/clauses.json` (or the "Inspect parsed clauses" table in the app) and compare several clauses against the PDF**,
  including definitions, schedules and amendment items. Parser fixes may be needed for real layouts.
* Windows-specific behaviour (commands below are standard but unverified here), and Python 3.11 specifically.

Tested library versions: pymupdf 2.1, spacy 3.8.18, chromadb 1.5.9, rank-bm25 0.2.2, networkx 3.7, pyvis 0.3.2,
streamlit 1.67.0, plotly 7.1.0, pandas 3.1.1, numpy 2.5.4, scikit-learn 1.9.1, groq 1.7.0, pytest 9.2.0.
`sentence-transformers` was not installed in the sandbox.

## Known limitations / what remains for you

1. **Evaluation data**: the 60 questions in `data/evaluation/evaluation_questions.json` are empty slots. Writing and verifying
   them against the official PDFs is your research work. No results exist until you do it.
2. **Answer-level metrics are proxies by default** (word overlap): *answer correctness* = share of your `key_points` whose words appear
   in the answer; *unsupported claim rate* = share of answer sentences with no valid citation or low word overlap with the cited text.
   `--llm-judge` adds LLM-graded versions (`*_llm` columns). Both can be wrong, so manually audit a sample and report that audit.
3. **Scanned PDFs** are rejected (no OCR). Tables inside schedules are kept as plain text chunks.
4. **No automatic legal reasoning** about which version of a rule is currently in force; the tool shows linked amendment text for you to read.
5. Hyperparameters (RRF k, hop count, hub threshold, thresholds in `metrics.py`) are untuned defaults; consider reporting a small ablation
   (`RetrievalConfig` lets you switch graph / amendment / rerank on and off separately).

## Setup (Windows)

Install Python 3.11 from python.org (tick "Add python.exe to PATH"). Open **PowerShell** in the folder that contains `GraphFuse`.

```powershell
cd GraphFuse

# 1. Create and activate a virtual environment
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
#    If PowerShell blocks the script, run once:  Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
#    In Command Prompt (cmd.exe) use:            venv\Scripts\activate.bat

# 2. Install dependencies (large download: PyTorch is pulled in by sentence-transformers)
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. Configure the Groq API key
copy .env.example .env
notepad .env        # replace your_groq_api_key_here with your key from https://console.groq.com/keys
```

`.env` is ignored by git. Never paste your key into source files.

### Add the regulation PDFs

1. Download the **official** PDFs (the E-Waste (Management) Rules, 2022 and each amendment) and put them in `data/raw/`.
2. Copy `data/raw/documents_manifest.example.json` to `data/raw/documents_manifest.json` and describe each file
   (name, year, `is_amendment`, and `amends_document_ids` for amendments). Skipping the manifest works, but auto-detection can be wrong.

### Run the pipeline

```powershell
# 4. Parse PDFs -> data/processed/*.json, then embed into ChromaDB (first run downloads the embedding model)
python scripts/ingest_documents.py
#    Parse only, without embeddings:  python scripts/ingest_documents.py --skip-vector-index

# 5. Build the knowledge graph (also writes artifacts/graphs/knowledge_graph.html)
python scripts/build_knowledge_graph.py

# 6. Start the app
streamlit run app.py
```

You can instead upload and process PDFs from the app's **Documents** tab.

### Research experiments

```powershell
# Retrieval metrics only (Recall@5, MRR, nDCG@5, latency): no API key needed
python scripts/run_experiments.py

# Also generate answers with Groq and compute answer-level metrics
python scripts/run_experiments.py --with-generation --sleep 2

# Add LLM-judged correctness / unsupported-claim columns
python scripts/run_experiments.py --with-generation --llm-judge --sleep 2
```

Results go to `data/evaluation/results/run_<timestamp>/` (per-question CSVs, `summary.csv` with 95% bootstrap CIs, `run_info.json`)
and appear in the app's **Research evaluation** tab.

Metric definitions: **Recall@5** = share of gold evidence entries found in the top 5; **MRR** = 1/rank of the first relevant clause;
**nDCG@5** = binary-relevance nDCG over clauses matching gold evidence; **Evidence coverage** = share of gold entries the answer cites;
**Citation precision** = share of cited clauses that are gold-relevant; **Latency** = wall-clock seconds (retrieval, and retrieval + generation).

### Tests

```powershell
python -m pytest            # all tests
python -m pytest -v         # verbose
python -m pytest tests/test_clause_parser.py   # one file
```

## Project layout

```
app.py                      Streamlit dashboard (Ask / Documents / Knowledge graph / Research evaluation)
config/settings.py          paths, model names, parameters (secrets come from .env)
src/schemas.py              shared dataclasses (Clause, DocumentInfo, RetrievalResult)
src/pipeline.py             shared glue used by scripts and app (ingest, index, graph, retriever factory)
src/ingestion/              pdf_extractor, text_cleaner, clause_parser
src/retrieval/              embedding_model, vector_search (ChromaDB), bm25_search, hybrid_search (RRF + amendments), reranker
src/knowledge_graph/        entity_extractor, graph_builder, graph_expansion, graph_visualizer
src/generation/             prompt_templates, answer_generator (Groq)
src/evaluation/             metrics, experiment_runner
scripts/                    ingest_documents.py, build_knowledge_graph.py, run_experiments.py
tests/                      pytest suite (plus conftest.py with labelled fake fixtures)
data/ artifacts/            inputs, processed data, evaluation files, vector DB and graph outputs
```

`src/schemas.py` and `src/pipeline.py` are additions to the requested structure; they exist so the scripts and the app share
one implementation instead of duplicating code.

## Phase 2: checking PDF ingestion on a real document

Official Gazette PDFs contain the Hindi version first and the English version after it. GraphFuse keeps only the English text
(lines that are mostly Devanagari script are dropped) and removes Gazette headers, signature blocks and footnotes.

```powershell
# See what is extracted and cleaned, page by page (writes data\processed\inspect_<name>.txt)
python scripts/inspect_pdf.py data\raw\ewaste_rules_2022.pdf

# Parse the PDFs (no embeddings yet) and write data\processed\clauses.json + clauses_review.csv
python scripts/ingest_documents.py --skip-vector-index
```

Open `data\processed\clauses_review.csv` in Excel and compare it with the PDF: rule numbers, sub-rule and clause references, text, and
PDF page numbers. The ingestion script also warns about jumps in rule numbering (a sign that a rule heading was missed).

## Troubleshooting

* *"Could not load embedding model"* - the first run needs internet access to download it from Hugging Face.
* *"Vector index has N clauses but clauses.json has M"* - re-run `python scripts/ingest_documents.py`.
* *Few rules detected / odd splits* - inspect `clauses.json`; then adjust `src/ingestion/clause_parser.py` or describe the file in the manifest.
* *Groq errors* - check the key in `.env`, your rate limits, and that `GROQ_MODEL` is currently available.
