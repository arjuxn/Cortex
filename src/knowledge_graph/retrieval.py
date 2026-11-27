"""Hybrid retrieval across semantic, keyword and graph indexes."""

from collections import Counter, defaultdict
from pathlib import Path
import json
import math
import re

import networkx as nx

from .embeddings import EmbeddingStore


class RetrievalError(Exception):
    """Raised when retrieval cannot be completed."""


STOP_WORDS = {
    "a", "about", "all", "am", "an", "and", "any", "are", "as", "at",
    "be", "been", "being", "brief", "briefly", "but", "by", "can", "concise", "could",
    "describe", "did", "do", "does", "doing", "done", "explain", "faced", "find",
    "facing", "for", "from", "get", "give", "got", "had", "has", "have",
    "having", "he", "her", "here", "hers", "hey", "hi", "him", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "just", "know", "like", "locate",
    "me", "mean", "more", "my", "note", "notes", "of", "on", "or", "our",
    "out", "please", "quick", "quickly", "say", "search", "she", "should", "show",
    "so", "some", "summarize", "summary", "tell", "than", "that", "the",
    "their", "them", "then", "there", "these", "they", "this", "those",
    "to", "too", "up", "us", "was", "we", "were", "what", "when", "where",
    "which", "who", "whom", "why", "will", "with", "would", "write", "you", "your",
}


_NOTE_LOOKUP_PATTERNS = (
    re.compile(
        r"\b(?:find|locate|open|show)\s+(?:me\s+)?(?:the\s+)?note\s+(?:about\s+)?(?P<target>.+)$",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"\bwhat\s+did\s+i\s+write\s+about\s+(?P<target>.+)$",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:give\s+me\s+)?(?:a\s+)?(?:concise\s+)?summary\s+of\s+(?P<target>.+)$",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"\bin\s+(?:my\s+|the\s+)?note\s+(?:about\s+)?(?P<target>.+)$",
        flags=re.IGNORECASE,
    ),
)


def extract_note_lookup_target(query: str) -> str:
    """Keep an explicitly requested note title intact, including stop words."""
    for pattern in _NOTE_LOOKUP_PATTERNS:
        match = pattern.search(str(query or "").strip())
        if match:
            return match.group("target").strip(" .?!:;\"'")
    return ""


def tokenize(text: str) -> list[str]:
    """Tokenize text while preserving useful technical terms."""
    raw_tokens = re.findall(
        r"[a-zA-Z0-9_+#.-]+",
        str(text or "").casefold(),
    )

    return [
        token.strip(".-")
        for token in raw_tokens
        if token.strip(".-")
    ]


def extract_query_terms(query: str) -> list[str]:
    """
    Extract meaningful query terms by stripping conversational filler words.

    Falls back to all tokens when every word in the query is a stop word.
    """
    tokens = tokenize(query)
    if not tokens:
        return []

    filtered = [
        token for token in tokens
        if token not in STOP_WORDS and len(token) > 1
    ]
    return filtered or tokens


class BM25Index:
    """BM25 search with stopword-filtered query matching and title/path/tag boosts."""

    def __init__(
        self,
        records: list[dict],
        k1: float = 1.5,
        b: float = 0.75,
    ):
        self.records = records
        self.k1 = k1
        self.b = b

        self.documents: list[list[str]] = []
        self.title_documents: list[list[str]] = []
        self.path_documents: list[list[str]] = []
        self.heading_documents: list[list[str]] = []
        self.tag_documents: list[list[str]] = []

        for record in records:
            title = str(record.get("title", ""))
            path = str(record.get("relative_path", ""))
            body = str(
                record.get("body", record.get("content", ""))
            )
            tags = " ".join(
                str(tag) for tag in record.get("tags", [])
            )
            headings = " ".join(
                str(heading)
                for heading in record.get("headings", [])
            )
            aliases = " ".join(
                str(alias)
                for alias in record.get("aliases", [])
            )

            self.title_documents.append(tokenize(" ".join([title, aliases])))
            self.path_documents.append(tokenize(path))
            self.heading_documents.append(tokenize(headings))
            self.tag_documents.append(tokenize(tags))

            self.documents.append(
                tokenize(" ".join([
                    title,
                    aliases,
                    path,
                    body,
                    tags,
                    headings,
                ]))
            )

        self.lengths = [
            len(document)
            for document in self.documents
        ]

        self.average_length = (
            sum(self.lengths) / len(self.lengths)
            if self.lengths else 0
        )

        self.term_frequencies = [
            Counter(document)
            for document in self.documents
        ]

        document_frequency = Counter()

        for document in self.documents:
            document_frequency.update(set(document))

        total_documents = len(self.documents)

        self.idf = {
            term: math.log(
                1 + (
                    total_documents - frequency + 0.5
                ) / (frequency + 0.5)
            )
            for term, frequency in document_frequency.items()
        }

    def search(
        self,
        query: str,
        top_k: int = 10,
    ) -> list[dict]:
        query_terms = extract_query_terms(query)

        if not query_terms or not self.documents:
            return []

        unique_terms = set(query_terms)
        normalized_query = " ".join(query_terms)

        results = []

        for index, frequencies in enumerate(
            self.term_frequencies
        ):
            bm25_score = 0.0
            length = self.lengths[index]
            matched_doc_terms = 0

            for term in query_terms:
                frequency = frequencies.get(term, 0)

                if frequency == 0:
                    continue

                matched_doc_terms += 1
                idf = self.idf.get(term, 0.0)

                denominator = frequency + self.k1 * (
                    1 - self.b
                    + self.b * length / max(
                        self.average_length,
                        1,
                    )
                )

                bm25_score += idf * (
                    frequency * (self.k1 + 1)
                ) / denominator

            title_tokens = self.title_documents[index]
            path_tokens = self.path_documents[index]
            heading_tokens = self.heading_documents[index]
            tag_tokens = self.tag_documents[index]

            title_set = set(title_tokens)
            path_set = set(path_tokens)
            heading_set = set(heading_tokens)
            tag_set = set(tag_tokens)

            title_matches = len(unique_terms & title_set)
            path_matches = len(unique_terms & path_set)
            heading_matches = len(unique_terms & heading_set)
            tag_matches = len(unique_terms & tag_set)

            score = bm25_score

            # Give exact title, heading, tag and path matches more importance
            # than incidental mentions in a long note.
            score += title_matches * 3.5
            score += heading_matches * 1.5
            score += tag_matches * 1.5
            score += path_matches * 1.25

            title_text = " ".join(title_tokens)
            path_text = " ".join(path_tokens)

            if normalized_query and normalized_query in title_text:
                score += 6.0

            if normalized_query and normalized_query in path_text:
                score += 3.0

            # Reward title/path/heading coverage of the actual query terms.
            metadata_coverage = (
                len(unique_terms & (title_set | path_set | heading_set | tag_set))
                / len(unique_terms)
            )
            doc_coverage = (
                len(unique_terms & set(frequencies))
                / len(unique_terms)
            )

            score += metadata_coverage * 3.0
            score += doc_coverage * 1.5

            if score > 0 and (matched_doc_terms > 0 or metadata_coverage > 0):
                result = dict(self.records[index])
                result["score"] = float(score)
                result["keyword_score"] = float(score)
                result["doc_coverage"] = float(doc_coverage)
                result["title_coverage"] = float(title_matches / len(unique_terms))
                results.append(result)

        return sorted(
            results,
            key=lambda item: item["score"],
            reverse=True,
        )[:max(0, top_k)]


class HybridRetriever:
    """Combine semantic, keyword and graph-based retrieval with calibrated fusion."""

    def __init__(
        self,
        index_path: str | Path = "data/parsed_notes.jsonl",
        graph_path: str | Path = "data/knowledge_graph.graphml",
        embedding_store: EmbeddingStore | None = None,
        semantic_weight: float = 0.45,
        keyword_weight: float = 0.45,
        graph_weight: float = 0.15,
        rrf_k: int = 60,
    ):
        self.index_path = Path(
            index_path
        ).expanduser().resolve()

        self.graph_path = Path(
            graph_path
        ).expanduser().resolve()

        self.embedding_store = embedding_store

        self.semantic_weight = semantic_weight
        self.keyword_weight = keyword_weight
        self.graph_weight = graph_weight
        self.rrf_k = rrf_k

        self.records = self._load_records()

        self.records_by_path = {
            record["relative_path"]: record
            for record in self.records
        }

        self.records_by_id = {
            str(record.get("id", "")): record
            for record in self.records
        }

        self.keyword_index = BM25Index(self.records)
        self.graph = self._load_graph()

    def _load_records(self) -> list[dict]:
        if not self.index_path.is_file():
            raise FileNotFoundError(
                f"Note index not found: {self.index_path}"
            )

        records = []

        with self.index_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            for line_number, line in enumerate(
                file,
                start=1,
            ):
                if not line.strip():
                    continue

                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise RetrievalError(
                        f"Invalid JSON on line {line_number}: {error}"
                    ) from error

                if record.get("relative_path"):
                    records.append(record)

        return records

    def _load_graph(self):
        if not self.graph_path.is_file():
            return nx.MultiDiGraph()

        try:
            return nx.read_graphml(self.graph_path)
        except Exception as error:
            raise RetrievalError(
                f"Could not load knowledge graph: {error}"
            ) from error

    def _get_embedding_store(self) -> EmbeddingStore:
        if self.embedding_store is None:
            self.embedding_store = EmbeddingStore(
                index_path=(
                    self.index_path.parent
                    / "hybrid_embeddings.npz"
                ),
                metadata_path=(
                    self.index_path.parent
                    / "hybrid_embeddings_metadata.json"
                ),
            )

        return self.embedding_store

    @staticmethod
    def _normalize_folder(folder: str | None) -> str:
        if not folder:
            return ""

        return (
            folder.strip()
            .replace("\\", "/")
            .strip("/")
        ).casefold()

    @classmethod
    def _in_folder(
        cls,
        record: dict,
        folder: str | None,
    ) -> bool:
        normalized_folder = cls._normalize_folder(folder)

        if not normalized_folder:
            return True

        path = str(
            record.get("relative_path", "")
        ).replace("\\", "/").strip("/").casefold()

        return (
            path.startswith(normalized_folder + "/")
            or path == normalized_folder
        )

    def _filter_results(
        self,
        results: list[dict],
        folder: str | None,
    ) -> list[dict]:
        return [
            result
            for result in results
            if self._in_folder(result, folder)
        ]

    def _graph_search(
        self,
        seed_results: list[dict],
        folder: str | None,
        top_k: int,
    ) -> list[dict]:
        """
        Expand only from high-confidence anchor seeds across direct note links
        (LINKS_TO) and rare, informative shared tags (HAS_TAG).

        Folder containment and attachments are intentionally NOT used as
        retrieval bridges because notes in the same directory are often
        unrelated to a specific query.
        """
        scores: dict[str, float] = defaultdict(float)
        reasons: dict[str, list[str]] = defaultdict(list)

        path_to_node = {
            str(data.get("path", "")): node_id
            for node_id, data in self.graph.nodes(data=True)
            if data.get("node_type") == "note"
        }

        for seed_idx, seed in enumerate(seed_results[:3]):
            seed_path = seed.get("relative_path")
            seed_title = seed.get("title", seed_path)
            seed_node = path_to_node.get(seed_path)

            if not seed_node or seed_node not in self.graph:
                continue

            seed_weight = 1.0 / (seed_idx + 1)

            # 1. Direct note-to-note links (wikilinks / markdown links)
            for _, target_node, edge_data in self.graph.out_edges(seed_node, data=True):
                if edge_data.get("relationship") != "LINKS_TO":
                    continue
                target_data = self.graph.nodes.get(target_node, {})
                if target_data.get("node_type") != "note":
                    continue
                related_path = target_data.get("path")
                related_record = self.records_by_path.get(related_path)
                if related_record and self._in_folder(related_record, folder):
                    scores[related_path] += 1.0 * seed_weight
                    reasons[related_path].append(f"Linked from {seed_title}")

            for source_node, _, edge_data in self.graph.in_edges(seed_node, data=True):
                if edge_data.get("relationship") != "LINKS_TO":
                    continue
                source_data = self.graph.nodes.get(source_node, {})
                if source_data.get("node_type") != "note":
                    continue
                related_path = source_data.get("path")
                related_record = self.records_by_path.get(related_path)
                if related_record and self._in_folder(related_record, folder):
                    scores[related_path] += 0.9 * seed_weight
                    reasons[related_path].append(f"Links to {seed_title}")

            # 2. Specific shared tags (ignore ultra-generic or numeric-only tags)
            for _, tag_node, edge_data in self.graph.out_edges(seed_node, data=True):
                if edge_data.get("relationship") != "HAS_TAG":
                    continue
                tag_data = self.graph.nodes.get(tag_node, {})
                if tag_data.get("node_type") != "tag":
                    continue

                tag_name = str(tag_data.get("name", ""))
                if not tag_name or tag_name.isdigit():
                    continue

                tag_degree = self.graph.in_degree(tag_node)
                if tag_degree > 12 or tag_degree < 2:
                    continue

                tag_weight = (0.30 * seed_weight) / math.log2(2 + tag_degree)

                for related_node, _, _ in self.graph.in_edges(tag_node, data=True):
                    if related_node == seed_node:
                        continue
                    related_data = self.graph.nodes.get(related_node, {})
                    if related_data.get("node_type") != "note":
                        continue
                    related_path = related_data.get("path")
                    related_record = self.records_by_path.get(related_path)
                    if related_record and self._in_folder(related_record, folder):
                        scores[related_path] += tag_weight
                        reasons[related_path].append(
                            f"Shared #{tag_name} with {seed_title}"
                        )

        results = []
        for path, score in scores.items():
            record = dict(self.records_by_path[path])
            record["score"] = float(score)
            record["graph_score"] = float(score)
            record["graph_reasons"] = list(dict.fromkeys(reasons[path]))[:3]
            results.append(record)

        return sorted(
            results,
            key=lambda item: item["score"],
            reverse=True,
        )[:top_k]

    def _title_match_boost(self, record: dict, query: str) -> float:
        query_terms = set(extract_query_terms(query))
        if not query_terms:
            return 0.0

        normalized_query = " ".join(extract_query_terms(query))
        title = str(record.get("title", ""))
        aliases = " ".join(str(a) for a in record.get("aliases", []))
        relative_path = str(record.get("relative_path", ""))
        headings = " ".join(str(h) for h in record.get("headings", []))

        title_tokens = tokenize(" ".join([title, aliases]))
        title_terms = set(title_tokens)
        path_tokens = tokenize(relative_path)
        path_terms = set(path_tokens)
        heading_terms = set(tokenize(headings))

        title_coverage = len(query_terms & title_terms) / len(query_terms)
        path_coverage = len(query_terms & path_terms) / len(query_terms)
        heading_coverage = len(query_terms & heading_terms) / len(query_terms)

        boost = (
            title_coverage * 0.35
            + heading_coverage * 0.12
            + path_coverage * 0.16
        )

        title_text = " ".join(title_tokens)
        path_text = " ".join(path_tokens)
        lookup_target = extract_note_lookup_target(query)
        lookup_terms = set(tokenize(lookup_target))
        lookup_normalized = " ".join(tokenize(lookup_target))

        # A person asking for a note by its exact title or folder-qualified
        # path is signaling a document lookup, not a semantic survey.  Make
        # that deterministic signal strong enough to beat incidental mentions
        # in long notes and embedding-neighbor noise.
        if normalized_query and normalized_query == title_text:
            boost += 1.50
        elif normalized_query and normalized_query == path_text:
            boost += 1.35
        elif normalized_query and normalized_query in title_text:
            boost += 0.70
        elif normalized_query and normalized_query in path_text:
            boost += 0.55

        # Use the exact target named in a note-lookup request. This preserves
        # legitimate titles such as "About" that are otherwise conversational
        # stop words, and it prevents a broad body mention from winning.
        if lookup_normalized and lookup_normalized == title_text:
            boost += 1.75
        elif lookup_normalized and lookup_normalized == path_text:
            boost += 1.55
        elif lookup_normalized and lookup_normalized in title_text:
            boost += 0.85
        elif lookup_normalized and lookup_normalized in path_text:
            boost += 0.70

        # A two-or-more-term folder/title overlap is a useful target signal
        # even when the query includes a descriptive word absent from the path.
        match_terms = lookup_terms or query_terms
        metadata_overlap = len(match_terms & (title_terms | path_terms))
        if len(match_terms) >= 2 and metadata_overlap >= 2:
            boost += 0.90 * (metadata_overlap / len(match_terms))

        return boost

    def _select_anchor_seeds(
        self,
        semantic_results: list[dict],
        keyword_results: list[dict],
    ) -> list[dict]:
        """Pick only high-confidence top hits as graph expansion anchors."""
        anchors: list[dict] = []
        seen: set[str] = set()

        if keyword_results:
            top_kw = keyword_results[0]["score"]
            for item in keyword_results[:3]:
                if item["score"] >= max(3.0, top_kw * 0.55):
                    path = item["relative_path"]
                    if path not in seen:
                        seen.add(path)
                        anchors.append(item)

        if semantic_results:
            top_sem = semantic_results[0]["score"]
            for item in semantic_results[:3]:
                if item["score"] >= max(0.35, top_sem * 0.70):
                    path = item["relative_path"]
                    if path not in seen:
                        seen.add(path)
                        anchors.append(item)

        return anchors[:3]

    def _fuse_results(
        self,
        query: str,
        semantic_results: list[dict],
        keyword_results: list[dict],
        graph_results: list[dict],
        use_semantic: bool,
        use_keyword: bool,
        use_graph: bool,
    ) -> list[dict]:
        """Calibrated hybrid fusion combining normalized signal strength and rank."""
        candidates: dict[str, dict] = {}
        sem_scores: dict[str, float] = {}
        kw_scores: dict[str, float] = {}
        graph_scores: dict[str, float] = {}
        matched_chunks_by_path: dict[str, list[dict]] = {}
        graph_reasons_by_path: dict[str, list[str]] = {}

        for item in semantic_results:
            path = item["relative_path"]
            base_record = self.records_by_path.get(path, item)
            candidates[path] = dict(base_record)
            raw_sem = max(0.0, float(item.get("semantic_score", item.get("score", 0.0))))
            # Calibrate cosine similarity (MiniLM noise floor is ~0.18).
            sem_scores[path] = max(0.0, (raw_sem - 0.15) / 0.75)
            if item.get("matched_chunks"):
                matched_chunks_by_path[path] = item["matched_chunks"]

        max_kw = max((item["score"] for item in keyword_results), default=0.0)
        for item in keyword_results:
            path = item["relative_path"]
            if path not in candidates:
                candidates[path] = dict(self.records_by_path.get(path, item))
            raw_kw = max(0.0, float(item["score"]))
            # Smooth saturation + relative scaling so weak 1-word matches stay low.
            saturated = raw_kw / (raw_kw + 5.0)
            relative = (raw_kw / max_kw) if max_kw > 0 else 0.0
            kw_scores[path] = 0.5 * saturated + 0.5 * relative

        max_graph = max((item["score"] for item in graph_results), default=0.0)
        for item in graph_results:
            path = item["relative_path"]
            if path not in candidates:
                candidates[path] = dict(self.records_by_path.get(path, item))
            raw_g = max(0.0, float(item["score"]))
            graph_scores[path] = (raw_g / max_graph) if max_graph > 0 else 0.0
            if item.get("graph_reasons"):
                graph_reasons_by_path[path] = item["graph_reasons"]

        # Normalize active retrieval weights.
        w_sem = self.semantic_weight if use_semantic else 0.0
        w_kw = self.keyword_weight if use_keyword else 0.0
        w_graph = self.graph_weight if use_graph else 0.0
        active_direct_weight = (w_sem + w_kw) or 1.0

        output: list[dict] = []
        for path, record in candidates.items():
            s_val = sem_scores.get(path, 0.0)
            k_val = kw_scores.get(path, 0.0)
            g_val = graph_scores.get(path, 0.0)
            title_boost = self._title_match_boost(record, query)

            # A pure graph neighbor with zero direct signal gets dampened so
            # unrelated graph neighbors never outrank direct semantic/keyword hits.
            direct_signal = (w_sem * s_val + w_kw * k_val) / active_direct_weight
            effective_graph = g_val * (1.0 if direct_signal > 0.05 else 0.35)

            combined = (
                w_sem * s_val
                + w_kw * k_val
                + w_graph * effective_graph
                + title_boost
            )

            record["score"] = float(combined)
            record["semantic_score"] = float(s_val)
            record["keyword_score"] = float(k_val)
            record["graph_score"] = float(effective_graph)
            record["title_match_score"] = float(title_boost)
            record["matched_chunks"] = matched_chunks_by_path.get(path, [])
            record["graph_reasons"] = graph_reasons_by_path.get(path, [])
            output.append(record)

        output.sort(key=lambda item: item["score"], reverse=True)
        return output

    @staticmethod
    def _apply_relevance_cutoff(
        results: list[dict],
        query: str,
    ) -> list[dict]:
        """
        Prune clearly unrelated tail results when the top result is strong.

        Never prunes the #1 result; only removes low-scoring trailing noise so
        irrelevant notes do not enter the LLM context.
        """
        if len(results) <= 1:
            return results

        top_score = results[0]["score"]
        if top_score <= 0:
            return []

        query_terms = set(extract_query_terms(query))
        filtered = [results[0]]
        top_is_explicit_note_lookup = results[0].get("title_match_score", 0.0) >= 0.75

        # Strong top match: require meaningful relative score or direct lexical/semantic hit.
        min_relative = 0.28 if top_score >= 0.45 else 0.20
        min_absolute = 0.16

        for item in results[1:]:
            score = item["score"]
            sem = item.get("semantic_score", 0.0)
            kw = item.get("keyword_score", 0.0)
            title_boost = item.get("title_match_score", 0.0)
            has_direct_graph = bool(
                item.get("graph_reasons")
                and any(r.startswith(("Linked from", "Links to")) for r in item["graph_reasons"])
            )

            # Once a title/path lookup has a decisive top result, including
            # loosely related semantic neighbors only dilutes answer evidence.
            # Keep another result only if it is itself a direct metadata match.
            if top_is_explicit_note_lookup and title_boost < 0.55:
                continue

            if score < min_absolute:
                continue

            if score >= top_score * min_relative:
                filtered.append(item)
                continue

            # Keep directly wikilinked neighbors of the anchor note if they have some relevance.
            if has_direct_graph and (sem >= 0.20 or kw >= 0.15 or title_boost > 0):
                filtered.append(item)
                continue

            if query_terms and title_boost >= 0.25:
                filtered.append(item)

        return filtered

    def search(
        self,
        query: str,
        top_k: int = 10,
        folder: str | None = None,
        use_semantic: bool = True,
        use_keyword: bool = True,
        use_graph: bool = True,
        strict_relevance: bool = True,
    ) -> list[dict]:
        query = query.strip()

        if not query or not self.records or top_k <= 0:
            return []

        candidate_count = max(top_k * 8, 30)

        semantic_results = []
        keyword_results = []
        graph_results = []

        if use_semantic:
            store = self._get_embedding_store()
            store.ensure_index(self.records)

            semantic_results = store.search(
                query,
                top_k=candidate_count,
            )

            semantic_results = self._filter_results(
                semantic_results,
                folder,
            )

        if use_keyword:
            keyword_results = self.keyword_index.search(
                query,
                top_k=candidate_count,
            )

            keyword_results = self._filter_results(
                keyword_results,
                folder,
            )

        if use_graph:
            if use_semantic or use_keyword:
                seeds = self._select_anchor_seeds(
                    semantic_results,
                    keyword_results,
                )
            else:
                # Graph-only mode: seed from keyword matches to locate starting nodes.
                seeds = self._filter_results(
                    self.keyword_index.search(query, top_k=5),
                    folder,
                )[:3]

            if seeds:
                graph_results = self._graph_search(
                    seeds,
                    folder,
                    candidate_count,
                )

        if not (use_semantic or use_keyword or use_graph):
            return []

        fused = self._fuse_results(
            query=query,
            semantic_results=semantic_results,
            keyword_results=keyword_results,
            graph_results=graph_results,
            use_semantic=use_semantic,
            use_keyword=use_keyword,
            use_graph=use_graph,
        )

        if strict_relevance and (use_semantic or use_keyword):
            fused = self._apply_relevance_cutoff(fused, query)

        return fused[:top_k]

    def search_folder(
        self,
        query: str,
        folder: str,
        top_k: int = 10,
    ) -> list[dict]:
        return self.search(
            query=query,
            top_k=top_k,
            folder=folder,
        )

    def get_folder_topics(
        self,
        folder: str = "",
        top_k: int = 10,
    ) -> list[dict]:
        """Rank immediate subfolders while preserving original casing."""
        prefix = self._normalize_folder(folder)
        counts = {}

        for record in self.records:
            path = str(
                record["relative_path"]
            ).replace("\\", "/").strip("/")

            parent = str(
                Path(path).parent
            ).replace("\\", "/")

            if parent == ".":
                parent = ""

            normalized_parent = parent.casefold()

            if prefix:
                if normalized_parent == prefix:
                    remainder = ""
                elif normalized_parent.startswith(prefix + "/"):
                    remainder = parent[len(prefix) + 1:]
                else:
                    continue
            else:
                remainder = parent

            if not remainder:
                continue

            immediate_folder = remainder.split("/")[0]
            normalized_name = immediate_folder.casefold()

            if normalized_name not in counts:
                counts[normalized_name] = {
                    "name": immediate_folder,
                    "note_count": 0,
                }

            counts[normalized_name]["note_count"] += 1

        results = sorted(
            counts.values(),
            key=lambda item: item["note_count"],
            reverse=True,
        )

        return results[:max(0, top_k)]
