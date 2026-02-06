# Causal Analysis and Interactive Reasoning over Conversational Data

This repository provides an end-to-end system for **query-driven causal explanation** and **multi-turn context-aware reasoning** over conversational transcripts with outcome labels (e.g., escalations, refunds, complaints).

## Overview

- **Task 1 — Query-driven causal explanation with evidence**  
  Given a natural-language analytical query and an outcome event, the system retrieves relevant dialogue spans, identifies causal factors, and returns a structured explanation with **evidence** (call IDs and dialogue spans) and **causal reasoning** (not just correlation).

- **Task 2 — Multi-turn context-aware query handling**  
  The same system supports follow-up questions: it keeps **context** (previous queries, explanations, call IDs, factors) and produces answers that are **consistent** with prior turns and grounded in the same corpus.

Evaluation targets:

- **ID Recall**: Retrieved call IDs match ground-truth evidence.
- **Faithfulness**: Responses are strictly derived from retrieved context (no hallucination).
- **Relevancy**: Responses address user intent, including in multi-turn queries.

## Project Structure

```
.
├── config.yaml
├── requirements.txt
├── README.md
├── data/
│   ├── Conversational_Transcript_Dataset.json   # Dataset (transcripts + intent)
│   ├── outcome_labels.csv                       # Optional: conversation_id, outcome_event
│   └── queries_dataset.csv                      # Query Id, Query, Category, System Output, Remarks
├── scripts/
│   ├── preprocess_data.py   # Preprocess raw corpus
│   ├── train_and_build.py   # Build retrieval index (and optionally train)
│   ├── run_system.py        # Run Task 1 / Task 2 / interactive
│   └── run_evaluation.py    # Run queries and compute metrics
├── src/
│   ├── config.py
│   ├── models.py            # Conversation, EvidenceSpan, CausalExplanation, SessionState
│   ├── data/                # load_corpus, load_outcome_labels, preprocess, build_span_index
│   ├── retrieval/           # EvidenceRetriever (embed + FAISS)
│   ├── explanation/         # CausalExplanationGenerator (evidence-grounded)
│   ├── multiturn/           # MultiTurnHandler (context-aware)
│   ├── evaluation/          # ID recall, faithfulness, relevancy
│   └── pipeline.py          # build_pipeline, run_task1, run_task2
└── cache/                   # Saved retriever index (created by train_and_build)
```

## Setup

### 1. Environment

**macOS / Linux (Terminal):**

```bash
cd /path/to/IIT
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows (Command Prompt or PowerShell):**

```cmd
cd C:\path\to\IIT
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On Windows, if `python` is not found, try `py -m venv .venv` and then `py scripts/...` for the commands below. Use the same path separators (`\` or `/`) in config paths; both work in Python.

### 2. Data format

**Dataset: `data/Conversational_Transcript_Dataset.json`**

- Single JSON: `{ "transcripts": [ ... ] }`.
- Each transcript: `transcript_id`, `intent` (outcome event), `conversation`: `[ { "speaker", "text" } ]`; optional: `domain`, `reason_for_call`, `time_of_interaction`.
- Config: `data.transcript_dataset_path: "data/Conversational_Transcript_Dataset.json"`. No separate labels file needed; `intent` is the outcome (e.g. "Escalation - Repeated Service Failures", "Delivery Investigation").

**Optional — `data/outcome_labels.csv`**: `conversation_id`, `outcome_event` (overrides for any conversation).

### 3. Build retrieval index (required before running queries)

Uses **data/Conversational_Transcript_Dataset.json**. Builds span index, embeds with sentence-transformers, and saves a FAISS index.

**macOS / Linux:**
```bash
python3 scripts/train_and_build.py --config config.yaml --save_index cache/retriever
```

**Windows:**
```cmd
python scripts/train_and_build.py --config config.yaml --save_index cache/retriever
```

First run downloads the embedding model; with 5000+ transcripts it may take several minutes. **Always run this step first** so that `cache/retriever` exists; then run queries with `--load_index cache/retriever` so the system does not rebuild the index on every run.

**Troubleshooting (segmentation fault / exit 139 on macOS):** If the process crashes with a segfault when building or searching a large index, try: (1) Use the pre-built index only: run `train_and_build.py` once, then always use `--load_index cache/retriever` when running the system. (2) In `config.yaml`, set `retrieval.index_type: "exact"` to avoid FAISS (slower search but more stable). (3) Ensure enough free RAM; close other apps when building the index.

### 4. Run Task 1 (single query)

**macOS / Linux:** use `python3`; **Windows:** use `python`. Example:

```bash
# macOS / Linux
python3 scripts/run_system.py --load_index cache/retriever --mode task1 --query "Why do customers escalate to a manager?" --outcome escalation
```

```cmd
REM Windows
python scripts/run_system.py --load_index cache/retriever --mode task1 --query "Why do customers escalate to a manager?" --outcome escalation
```

Output includes: summary, causal factors, and **call IDs** (evidence).

### 5. Run Task 2 (multi-turn / interactive)

**Single follow-up (macOS/Linux: `python3`; Windows: `python`):**

```bash
python3 scripts/run_system.py --load_index cache/retriever --mode task2 --query "Why do escalations happen?" --outcome escalation --session my_session
python3 scripts/run_system.py --load_index cache/retriever --mode task2 --query "Which of those factors is most common?" --session my_session
```

**Interactive:** run the same with `--mode interactive`; then type queries. Outcome can be set from the first query or via `--outcome`.

### 6. Evaluation

Run the query dataset and (optionally) compute metrics and write system outputs. Use `python3` on macOS/Linux and `python` on Windows.

```bash
python3 scripts/run_evaluation.py --queries_csv data/queries_dataset.csv --outcome escalation --output_csv data/queries_dataset_with_outputs.csv
```

With ground-truth call IDs (CSV columns: `Query Id`, then `call_id1`, `call_id2`, ...):

```bash
python3 scripts/run_evaluation.py --queries_csv data/queries_dataset.csv --ground_truth_ids data/ground_truth_call_ids.csv --output_csv data/queries_dataset_with_outputs.csv
```

## Query dataset (deliverable)

The submission must include a **query dataset in CSV** with columns:

- **Query Id**  
- **Query**  
- **Query Category**  
- **System Output**  
- **Remarks**

Example: `data/queries_dataset.csv`. After running the system or `run_evaluation.py`, fill **System Output** (and optionally **Remarks**) for each row. You can add more rows to cover multiple domains and follow-up complexity.

## Configuration

In `config.yaml`:

- **data.transcript_dataset_path**: dataset path (default: `data/Conversational_Transcript_Dataset.json`).
- **data.labels_path**: optional overrides for outcome labels.
- **retrieval**: `model_name`, `top_k_spans`, `top_k_conversations`.
- **explanation**: `model_name` or `use_openai: true` with `OPENAI_API_KEY`.
- **context**: `max_turns`, context options for Task 2.

## Design notes

- **Evidence-first**: Explanations are generated only from **retrieved** dialogue spans to maximize faithfulness.
- **Causal framing**: The generator is prompted to output causal factors and to cite call IDs, emphasizing causes rather than correlation.
- **Multi-turn**: `MultiTurnHandler` keeps a deterministic session state (accumulated call IDs, factors, last outcome) and expands follow-up queries for retrieval so answers stay grounded in the same data.

## Deliverables checklist

- [x] End-to-end implementation (Task 1 + Task 2)
- [x] Source code and config
- [x] `requirements.txt`
- [x] Query dataset CSV template (`data/queries_dataset.csv`)
- [x] README with setup and run instructions
- [ ] Technical report (to be written separately) with approach and evaluation results
- [ ] Trained model(s): run `train_and_build.py` to produce the retriever index; the explanation model uses a pre-trained Hugging Face model (optionally fine-tuned separately)

## License

Use as required by your course / institution.
