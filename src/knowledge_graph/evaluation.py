"""Retrieval and evidence quality evaluation utilities."""

from dataclasses import dataclass, field
from pathlib import PurePosixPath
import math
import time

from .retrieval import HybridRetriever
from .evidence import EvidenceSelector


@dataclass
class EvaluationCase:
    query: str
    expected_paths: list[str]
    folder: str | None = None
    forbidden_paths: list[str] = field(default_factory=list)


def _note_reference(record: dict) -> str:
    """Return a human-readable, reasonably disambiguated note reference."""
    title = str(record.get("title", "")).strip()
    path = str(record.get("relative_path", "")).replace("\\", "/")
    stem = PurePosixPath(path).stem.replace("_", " ").strip()
    parent = PurePosixPath(path).parent.name.replace("_", " ").strip()

    # Names such as "idea" are common and are not useful retrieval anchors
    # on their own. Pair them with their parent folder as a person would.
    if not title or title.casefold() in {"idea", "note", "notes", "untitled"}:
        return " ".join(part for part in (parent, stem) if part).strip() or stem
    return title


def generate_synthetic_cases(
    records: list[dict],
    total_cases: int = 100,
) -> list[EvaluationCase]:
    """
    Generate deterministic, note-grounded retrieval checks from a vault.

    Each query is a normal request someone could make in Cortex.  The expected
    result is deliberately the source note used to construct that query, so
    the suite measures whether title, heading, path, and natural-language
    summary requests return the intended document at rank one.
    """
    if total_cases < 1:
        return []

    usable = [
        record for record in records
        if str(record.get("relative_path", "")).strip()
    ]
    if not usable:
        return []

    usable.sort(key=lambda record: str(record["relative_path"]).casefold())
    cases: list[EvaluationCase] = []

    for index in range(total_cases):
        record = usable[index % len(usable)]
        path = str(record["relative_path"])
        reference = _note_reference(record)
        headings = [str(value).strip() for value in record.get("headings", []) if str(value).strip()]
        heading = headings[index % len(headings)] if headings else ""
        template = index % 4

        if template == 0:
            query = f"What did I write about {reference}?"
        elif template == 1:
            query = f"Give me a concise summary of {reference}."
        elif template == 2 and heading:
            query = f"Explain {heading} in my note about {reference}."
        else:
            query = f"Find the note about {reference}."

        cases.append(EvaluationCase(query=query, expected_paths=[path]))

    return cases


@dataclass
class CaseResult:
    query: str
    retrieved_paths: list[str]
    expected_paths: list[str]
    recall_at_k: float
    precision_at_k: float
    reciprocal_rank: float
    ndcg_at_k: float
    purity: float
    latency_ms: float
    passed: bool

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "retrieved_paths": self.retrieved_paths,
            "expected_paths": self.expected_paths,
            "recall_at_k": round(self.recall_at_k, 4),
            "precision_at_k": round(self.precision_at_k, 4),
            "reciprocal_rank": round(self.reciprocal_rank, 4),
            "ndcg_at_k": round(self.ndcg_at_k, 4),
            "purity": round(self.purity, 4),
            "latency_ms": round(self.latency_ms, 2),
            "passed": self.passed,
        }


def _dcg(relevances: list[int]) -> float:
    return sum(
        rel / math.log2(idx + 2)
        for idx, rel in enumerate(relevances)
    )


def evaluate_retrieval(
    retriever: HybridRetriever,
    cases: list[EvaluationCase],
    top_k: int = 5,
    use_semantic: bool = True,
    use_keyword: bool = True,
    use_graph: bool = True,
    evidence_selector: EvidenceSelector | None = None,
) -> dict:
    """Evaluate retrieval precision, recall, MRR, NDCG, and evidence purity."""
    selector = evidence_selector or EvidenceSelector()
    results: list[CaseResult] = []

    for case in cases:
        started = time.perf_counter()
        hits = retriever.search(
            query=case.query,
            top_k=top_k,
            folder=case.folder,
            use_semantic=use_semantic,
            use_keyword=use_keyword,
            use_graph=use_graph,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        retrieved_paths = [str(hit.get("relative_path", "")) for hit in hits]
        expected_set = {p.casefold() for p in case.expected_paths}
        forbidden_set = {p.casefold() for p in case.forbidden_paths}

        relevances = [
            1 if path.casefold() in expected_set else 0
            for path in retrieved_paths
        ]

        hits_expected = sum(relevances)
        recall = hits_expected / max(len(expected_set), 1)
        precision = hits_expected / max(len(retrieved_paths), 1)

        mrr = 0.0
        for idx, rel in enumerate(relevances, start=1):
            if rel > 0:
                mrr = 1.0 / idx
                break

        ideal_rels = [1] * min(len(expected_set), top_k)
        idcg = _dcg(ideal_rels) or 1.0
        ndcg = _dcg(relevances) / idcg

        # Check evidence purity (fraction of selected passages from expected notes
        # when expected notes exist).
        sources = [
            {
                "citation_id": idx + 1,
                "title": hit.get("title", ""),
                "relative_path": hit.get("relative_path", ""),
                "body": hit.get("body", hit.get("content", "")),
                "score": hit.get("score", 0.0),
                "semantic_score": hit.get("semantic_score", 0.0),
                "matched_chunks": hit.get("matched_chunks", []),
                "tags": hit.get("tags", []),
                "headings": hit.get("headings", []),
            }
            for idx, hit in enumerate(hits)
        ]
        passages = selector.select(case.query, sources)
        if passages and expected_set:
            purity = sum(
                1 for p in passages if p.relative_path.casefold() in expected_set
            ) / len(passages)
        else:
            purity = 0.0 if expected_set else 1.0

        has_forbidden = any(p.casefold() in forbidden_set for p in retrieved_paths)
        passed = mrr >= 1.0 and not has_forbidden

        results.append(
            CaseResult(
                query=case.query,
                retrieved_paths=retrieved_paths,
                expected_paths=case.expected_paths,
                recall_at_k=recall,
                precision_at_k=precision,
                reciprocal_rank=mrr,
                ndcg_at_k=ndcg,
                purity=purity,
                latency_ms=elapsed_ms,
                passed=passed,
            )
        )

    total = max(len(results), 1)
    return {
        "total_cases": len(results),
        "passed_cases": sum(1 for r in results if r.passed),
        "mean_recall": round(sum(r.recall_at_k for r in results) / total, 4),
        "mean_precision": round(sum(r.precision_at_k for r in results) / total, 4),
        "mrr": round(sum(r.reciprocal_rank for r in results) / total, 4),
        "mean_ndcg": round(sum(r.ndcg_at_k for r in results) / total, 4),
        "mean_evidence_purity": round(sum(r.purity for r in results) / total, 4),
        "mean_latency_ms": round(sum(r.latency_ms for r in results) / total, 2),
        "cases": [r.to_dict() for r in results],
    }
