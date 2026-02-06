"""Load and validate configuration."""
from pathlib import Path
from typing import Any

import yaml


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML config. Default: project_root/config.yaml."""
    root = Path(__file__).resolve().parent.parent
    path = Path(config_path) if config_path else root / "config.yaml"
    if not path.exists():
        return _default_config()
    with open(path) as f:
        cfg = yaml.safe_load(f)
    # Resolve paths relative to project root
    for key in ("corpus_dir", "labels_path", "output_dir", "cache_dir", "transcript_dataset_path"):
        if key in cfg.get("data", {}):
            p = cfg["data"][key]
            if p and not Path(p).is_absolute():
                cfg["data"][key] = str(root / p)
    return cfg


def _default_config() -> dict[str, Any]:
    root = Path(__file__).resolve().parent.parent
    return {
        "data": {
            "transcript_dataset_path": str(root / "data" / "Conversational_Transcript_Dataset.json"),
            "corpus_dir": str(root / "data" / "corpus"),
            "labels_path": str(root / "data" / "outcome_labels.csv"),
            "output_dir": str(root / "outputs"),
            "cache_dir": str(root / "cache"),
        },
        "retrieval": {
            "model_name": "sentence-transformers/all-MiniLM-L6-v2",
            "index_type": "faiss",
            "top_k_conversations": 20,
            "top_k_spans": 50,
            "min_span_length": 10,
            "max_span_length": 512,
        },
        "explanation": {
            "model_name": "google/flan-t5-base",
            "max_input_length": 2048,
            "max_output_length": 512,
            "evidence_first": True,
            "temperature": 0.3,
            "use_openai": False,
        },
        "context": {
            "max_turns": 10,
            "max_context_tokens": 4096,
            "include_evidence_in_context": True,
            "include_factors_in_context": True,
        },
        "evaluation": {
            "id_recall_at_k": [1, 5, 10, 20],
            "faithfulness_ngram_window": 3,
        },
    }
