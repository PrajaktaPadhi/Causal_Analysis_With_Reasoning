#!/usr/bin/env python3
"""Build retrieval index and optionally train/fine-tune models. Saves index to cache."""
import argparse
import sys
from pathlib import Path

# Project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.data import load_corpus, load_outcome_labels, preprocess_corpus, build_span_index
from src.retrieval import EvidenceRetriever


def main():
    p = argparse.ArgumentParser(description="Build retrieval index from corpus")
    p.add_argument("--config", default=None, help="Path to config.yaml")
    p.add_argument("--save_index", default="cache/retriever", help="Where to save retriever index")
    args = p.parse_args()

    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    ret_cfg = cfg["retrieval"]

    print("Loading corpus (including Conversational_Transcript_Dataset.json if configured)...")
    transcript_path = data_cfg.get("transcript_dataset_path")
    conversations = load_corpus(data_cfg["corpus_dir"], transcript_dataset_path=transcript_path)
    labels = load_outcome_labels(data_cfg["labels_path"]) if data_cfg.get("labels_path") else {}
    conversations = preprocess_corpus(conversations, outcome_labels=labels)
    print(f"Loaded {len(conversations)} conversations")

    print("Building span index...")
    span_pairs = build_span_index(
        conversations,
        min_span_length=ret_cfg.get("min_span_length", 10),
        max_span_length=ret_cfg.get("max_span_length", 512),
    )
    print(f"Built {len(span_pairs)} spans")

    retriever = EvidenceRetriever(
        model_name=ret_cfg["model_name"],
        index_type=ret_cfg.get("index_type", "faiss"),
        top_k_spans=ret_cfg.get("top_k_spans", 50),
        top_k_conversations=ret_cfg.get("top_k_conversations", 20),
    )
    retriever.build_index(span_pairs)

    save_path = Path(args.save_index)
    save_path.mkdir(parents=True, exist_ok=True)
    retriever.save(save_path)
    print(f"Saved retriever to {save_path}")


if __name__ == "__main__":
    main()
