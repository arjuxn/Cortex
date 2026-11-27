"""Run a deterministic 100-query retrieval benchmark against a Cortex index."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.knowledge_graph.evaluation import (
    evaluate_retrieval,
    generate_synthetic_cases,
)
from src.knowledge_graph.retrieval import HybridRetriever


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", default="data/parsed_notes.jsonl")
    parser.add_argument("--graph", default="data/knowledge_graph.graphml")
    parser.add_argument("--cases", type=int, default=100)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    retriever = HybridRetriever(index_path=args.index, graph_path=args.graph)
    cases = generate_synthetic_cases(retriever.records, total_cases=args.cases)
    report = evaluate_retrieval(retriever, cases, top_k=args.top_k)
    report["suite"] = "synthetic-note-retrieval"

    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
