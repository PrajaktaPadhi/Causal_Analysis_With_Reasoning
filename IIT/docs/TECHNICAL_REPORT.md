# Technical Report: Causal Analysis and Interactive Reasoning over Conversational Data

## 1. Problem Summary

Large-scale conversational systems produce multi-turn dialogue transcripts with outcome labels (e.g., escalations, refunds, complaints). The goal is to move from **event detection** to **causal analysis** and **interactive reasoning**: (1) answer “why” questions with evidence-grounded, causal explanations, and (2) support multi-turn follow-up queries while keeping context and consistency.

## 2. Approach

### 2.1 Data and Preprocessing

- **Corpus**: Conversations as JSON/JSONL with `conversation_id`, `turns` (speaker, text, turn_id, optional timestamp), and optional `outcome_event`.
- **Labels**: CSV mapping `conversation_id` → `outcome_event`.
- **Preprocessing**: Normalize turn IDs, filter short turns, attach outcome labels. Only conversations with an outcome label are used for causal analysis.
- **Span index**: Sliding windows over turns (configurable window size) produce dialogue spans. Each span is stored with its conversation ID and turn range for traceability.

### 2.2 Task 1: Query-Driven Causal Explanation with Evidence

1. **Retrieval**: User query (and optionally outcome event) is embedded with a sentence-transformer model. A FAISS index over span embeddings is used to retrieve top-k dialogue spans. Retrieved spans are tied to **call IDs** (conversation_id) for ID recall evaluation.
2. **Explanation generation**: A seq2seq model (e.g. FLAN-T5) is given only the **retrieved evidence** and the query/outcome. The prompt asks for a short summary and causal factors, with explicit citation of Call IDs. This **evidence-first** design keeps outputs faithful to the retrieved context.
3. **Output**: Structured `CausalExplanation`: summary, list of causal factors (with evidence references), evidence spans, and **list of call IDs** for evaluation.

### 2.3 Task 2: Multi-Turn Context-Aware Query Handling

1. **Session state**: For each session we keep: previous queries and explanations, accumulated **call IDs**, accumulated **causal factors**, and last **outcome event**.
2. **Follow-up resolution**: Follow-up queries are expanded for retrieval by appending the previous outcome and factor names, so the retriever returns context consistent with the conversation. Optionally, we bias toward spans from already-referenced call IDs to maintain coherence.
3. **Consistency**: All answers are generated from the same retrieval + explanation pipeline and the same corpus; the generator is always conditioned only on retrieved evidence.

### 2.4 Evaluation Metrics

- **ID Recall**: Fraction of ground-truth call IDs that appear in the system’s predicted call ID list; optionally recall@k.
- **Faithfulness**: N-gram overlap between the response and the allowed context (retrieved spans); higher overlap indicates less hallucination.
- **Relevancy**: Lexical overlap between query and response as a simple proxy for “addressing user intent”; can be extended with NLI or learned metrics.

## 3. Implementation Highlights

- **Retrieval**: `EvidenceRetriever` uses sentence-transformers and FAISS; index can be built once and saved/loaded from `cache/retriever`.
- **Explanation**: `CausalExplanationGenerator` uses Hugging Face Transformers (FLAN-T5) or optional OpenAI API; output is parsed into summary and factors with call ID references.
- **Multi-turn**: `MultiTurnHandler` holds explicit, deterministic context and rewrites follow-up queries for retrieval and generation.

## 4. Experiments and Results

*(To be filled after running on your corpus and query set.)*

- Dataset size (number of conversations, outcome distribution).
- Query set: number of single-turn vs follow-up, domains.
- ID Recall: mean and per-query; recall@1, @5, @10, @20 if applicable.
- Faithfulness: mean supported n-gram ratio.
- Relevancy: mean relevancy score.
- Ablations or variations (e.g., different retrieval k, different base model).

## 5. Usage Summary

See README for:

- Environment setup and `requirements.txt`.
- Data format and preprocessing.
- Building the retrieval index: `scripts/train_and_build.py`.
- Running Task 1: `scripts/run_system.py --mode task1 --query "..." --outcome escalation`.
- Running Task 2 / interactive: `scripts/run_system.py --mode interactive`.
- Evaluation: `scripts/run_evaluation.py` with optional ground-truth call IDs.

## 6. References

- Sentence-Transformers: https://www.sbert.net/
- FAISS: https://github.com/facebookresearch/faiss
- FLAN-T5: https://huggingface.co/google/flan-t5-base
