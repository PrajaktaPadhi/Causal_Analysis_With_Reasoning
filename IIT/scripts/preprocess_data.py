#!/usr/bin/env python3
"""Preprocess raw corpus and outcome labels into the format expected by the pipeline."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description="Preprocess conversational corpus")
    p.add_argument("--corpus_dir", default="data/corpus", help="Input corpus directory")
    p.add_argument("--labels_path", default="data/outcome_labels.csv", help="CSV: conversation_id, outcome_event")
    p.add_argument("--output_dir", default="data/processed", help="Output directory")
    args = p.parse_args()

    corpus_dir = Path(args.corpus_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Copy/link or convert; here we just ensure structure
    for f in corpus_dir.glob("**/*.json"):
        out = output_dir / f.relative_to(corpus_dir)
        out.parent.mkdir(parents=True, exist_ok=True)
        # Optionally validate and rewrite
        with open(f) as fp:
            data = json.load(fp)
        with open(out, "w") as fp:
            json.dump(data, fp, indent=2)
    for f in corpus_dir.glob("**/*.jsonl"):
        out = output_dir / f.relative_to(corpus_dir)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(f) as fp:
            content = fp.read()
        with open(out, "w") as fp:
            fp.write(content)

    print(f"Processed corpus from {corpus_dir} -> {output_dir}")
    if Path(args.labels_path).exists():
        print(f"Labels: {args.labels_path}")
    else:
        print("No labels file found; create outcome_labels.csv with conversation_id, outcome_event")


if __name__ == "__main__":
    main()
