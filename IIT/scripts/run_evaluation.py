#!/usr/bin/env python3
"""Run system on query dataset and compute ID Recall, Faithfulness, Relevancy."""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.pipeline import build_pipeline, run_task1, run_task2
from src.evaluation import evaluate_explanation


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    p.add_argument("--queries_csv", default="data/queries_dataset.csv")
    p.add_argument("--outcome", default="escalation")
    p.add_argument("--output_csv", default=None, help="Write system outputs to this CSV")
    p.add_argument("--ground_truth_ids", default=None, help="Optional: CSV with Query Id, call_id1, call_id2, ...")
    args = p.parse_args()

    cfg = load_config(args.config)
    pipeline = build_pipeline(cfg)

    gt_by_query = {}
    if args.ground_truth_ids and Path(args.ground_truth_ids).exists():
        with open(args.ground_truth_ids) as f:
            r = csv.DictReader(f)
            for row in r:
                qid = row.get("Query Id", "").strip()
                ids = [v.strip() for k, v in row.items() if k != "Query Id" and v.strip()]
                gt_by_query[qid] = ids

    rows = []
    with open(args.queries_csv) as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        for row in reader:
            qid = row.get("Query Id", "").strip()
            query = row.get("Query", "").strip()
            if not query:
                rows.append(row)
                continue
            expl = run_task1(pipeline, query, args.outcome)
            row["System Output"] = expl.summary + " | Call IDs: " + ", ".join(expl.call_ids[:15])
            metrics = evaluate_explanation(
                expl,
                ground_truth_call_ids=gt_by_query.get(qid),
                allowed_context=" ".join(s.text for s in expl.evidence_spans),
            )
            row["Remarks"] = (row.get("Remarks") or "") + " | " + str(metrics)
            rows.append(row)

    if args.output_csv:
        with open(args.output_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)
        print(f"Wrote {args.output_csv}")

    for row in rows:
        if row.get("System Output"):
            print(row["Query Id"], "->", row["System Output"][:80] + "...")


if __name__ == "__main__":
    main()
