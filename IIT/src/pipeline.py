"""End-to-end pipeline: load corpus, build retriever, run Task 1 and Task 2."""
from pathlib import Path
from typing import List, Optional

from src.config import load_config
from src.models import Conversation, CausalExplanation, EvidenceSpan
from src.data import load_corpus, load_outcome_labels, preprocess_corpus, build_span_index
from src.retrieval import EvidenceRetriever
from src.explanation import CausalExplanationGenerator
from src.multiturn import MultiTurnHandler


def build_pipeline(config: dict | None = None, retriever_path: str | Path | None = None):
    """Build retrieval + explanation pipeline from config. If retriever_path is set, load retriever from disk and skip building from corpus."""
    cfg = config or load_config()
    data_cfg = cfg["data"]
    ret_cfg = cfg["retrieval"]
    exp_cfg = cfg["explanation"]
    ctx_cfg = cfg["context"]

    retriever = EvidenceRetriever(
        model_name=ret_cfg["model_name"],
        index_type=ret_cfg.get("index_type", "faiss"),
        top_k_spans=ret_cfg.get("top_k_spans", 50),
        top_k_conversations=ret_cfg.get("top_k_conversations", 20),
    )

    conversations: List[Conversation] = []
    load_path = Path(retriever_path).resolve() if retriever_path else None
    index_ready = load_path and load_path.is_dir() and (load_path / "spans.json").exists()
    if index_ready:
        retriever.load(load_path)
    else:
        if retriever_path:
            print(f"Pre-built index not found at {retriever_path}. Building from dataset (this may take several minutes)...")
        # Load and preprocess (transcript_dataset_path = Conversational_Transcript_Dataset.json)
        transcript_path = data_cfg.get("transcript_dataset_path")
        conversations = load_corpus(data_cfg["corpus_dir"], transcript_dataset_path=transcript_path)
        labels = load_outcome_labels(data_cfg["labels_path"]) if data_cfg.get("labels_path") else {}
        conversations = preprocess_corpus(conversations, outcome_labels=labels)
        span_pairs = build_span_index(
            conversations,
            min_span_length=ret_cfg.get("min_span_length", 10),
            max_span_length=ret_cfg.get("max_span_length", 512),
        )
        retriever.build_index(span_pairs)

    generator = CausalExplanationGenerator(
        model_name=exp_cfg["model_name"],
        max_input_length=exp_cfg.get("max_input_length", 2048),
        max_output_length=exp_cfg.get("max_output_length", 512),
        temperature=exp_cfg.get("temperature", 0.3),
        use_openai=exp_cfg.get("use_openai", False),
    )

    handler = MultiTurnHandler(
        retriever=retriever,
        generator=generator,
        max_turns=ctx_cfg.get("max_turns", 10),
        max_context_tokens=ctx_cfg.get("max_context_tokens", 4096),
        include_evidence_in_context=ctx_cfg.get("include_evidence_in_context", True),
        include_factors_in_context=ctx_cfg.get("include_factors_in_context", True),
    )

    return {
        "conversations": conversations,
        "retriever": retriever,
        "generator": generator,
        "handler": handler,
        "config": cfg,
    }


def run_task1(
    pipeline: dict,
    query: str,
    outcome_event: str,
) -> CausalExplanation:
    """Task 1: Single query -> causal explanation with evidence."""
    retriever = pipeline["retriever"]
    generator = pipeline["generator"]
    evidence = retriever.search(query, outcome_event=outcome_event)
    return generator.generate(query=query, outcome_event=outcome_event, evidence_spans=evidence)


def run_task2(
    pipeline: dict,
    query: str,
    session_id: str = "default",
    outcome_event: Optional[str] = None,
) -> CausalExplanation:
    """Task 2: Multi-turn; same pipeline with context."""
    return pipeline["handler"].respond(
        query=query,
        session_id=session_id,
        outcome_event=outcome_event,
    )
