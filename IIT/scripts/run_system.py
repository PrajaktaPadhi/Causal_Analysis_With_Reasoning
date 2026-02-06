#!/usr/bin/env python3
"""Run Task 1 (single query) or Task 2 (multi-turn) from CLI."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.pipeline import build_pipeline, run_task1, run_task2
from src.retrieval import EvidenceRetriever


def main():
    p = argparse.ArgumentParser(description="Run causal explanation system")
    p.add_argument("--config", default=None, help="Config path")
    p.add_argument("--mode", choices=["task1", "task2", "interactive"], default="task1")
    p.add_argument("--query", default="", help="Analytical query (Task 1)")
    p.add_argument("--outcome", default="escalation", help="Outcome event (e.g. escalation, refund)")
    p.add_argument("--session", default="default", help="Session ID for Task 2")
    p.add_argument("--load_index", default=None, help="Load pre-built retriever from path")
    args = p.parse_args()

    cfg = load_config(args.config)
    load_path = Path(args.load_index).resolve() if args.load_index else None
    index_ready = load_path and load_path.is_dir() and (load_path / "spans.json").exists()
    pipeline = build_pipeline(cfg, retriever_path=args.load_index)
    if index_ready:
        print(f"Using pre-built retriever from {load_path}")

    if args.mode == "task1":
        if not args.query:
            print("Provide --query for Task 1")
            sys.exit(1)
        expl = run_task1(pipeline, args.query, args.outcome)
        print("--- Summary ---")
        print(expl.summary)
        print("--- Factors ---")
        for f in expl.factors:
            print(f"  - {f.name}: {f.description}")
        print("--- Call IDs (evidence) ---")
        print(expl.call_ids)
        return

    if args.mode == "task2" and args.query:
        expl = run_task2(pipeline, args.query, session_id=args.session, outcome_event=args.outcome or None)
        print("--- Response ---")
        print(expl.summary)
        for f in expl.factors:
            print(f"  - {f.name}")
        print("Call IDs:", expl.call_ids)
        return

    if args.mode == "interactive" or (args.mode == "task2" and not args.query):
        print("Multi-turn interactive. Enter queries (empty line to stop). Outcome:", args.outcome or "(set from first query)")
        session_id = args.session
        outcome = args.outcome or None
        while True:
            try:
                q = input("Query> ").strip()
            except EOFError:
                break
            if not q:
                break
            expl = run_task2(pipeline, q, session_id=session_id, outcome_event=outcome)
            if expl.outcome_event and outcome is None:
                outcome = expl.outcome_event
            print("Summary:", expl.summary)
            print("Call IDs:", expl.call_ids[:10], "..." if len(expl.call_ids) > 10 else "")
            print()


if __name__ == "__main__":
    main()
