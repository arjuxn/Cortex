"""Section-coherent evidence extraction and grounded answer validation."""

from dataclasses import dataclass
import re

from .embeddings import split_markdown_sections


STOP_WORDS = {
    "a", "about", "all", "am", "an", "and", "any", "are", "as", "at",
    "be", "been", "being", "brief", "briefly", "but", "by", "can", "could",
    "describe", "did", "do", "does", "doing", "done", "explain", "faced",
    "facing", "for", "from", "get", "give", "got", "had", "has", "have",
    "having", "he", "her", "here", "hers", "hey", "hi", "him", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "just", "know", "like",
    "me", "mean", "more", "my", "note", "notes", "of", "on", "or", "our",
    "out", "please", "quick", "quickly", "say", "she", "should", "show",
    "so", "some", "summarize", "summary", "tell", "than", "that", "the",
    "their", "them", "then", "there", "these", "they", "this", "those",
    "to", "too", "up", "us", "was", "we", "were", "what", "when", "where",
    "which", "who", "whom", "why", "will", "with", "would", "you", "your",
}

TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9_+#.-]+")
SENTENCE_PATTERN = re.compile(r"(?<=[.!?])\s+")
FENCE_PATTERN = re.compile(r"^\s*(```+|~~~+)")

META_SENTENCE_PREFIXES = (
    "the notes do not",
    "your notes do not",
    "the provided notes do not",
    "the supplied evidence does not",
    "the evidence does not",
    "based on your notes",
    "according to your notes",
    "in summary",
    "here is",
)


def tokenize(text: str) -> list[str]:
    """Tokenize text and remove common stop words."""
    tokens = TOKEN_PATTERN.findall(str(text).casefold())

    return [
        token.strip(".-")
        for token in tokens
        if token.strip(".-")
        and token.strip(".-") not in STOP_WORDS
    ]


def _stem_token(token: str) -> str:
    """Lightweight suffix normalization for lexical overlap checks."""
    if len(token) <= 4:
        return token
    for suffix in ("ingly", "edly", "ing", "ied", "ies", "ed", "es", "ly", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[:-len(suffix)]
    return token


@dataclass
class EvidencePassage:
    """A context-preserving passage extracted from a source note."""

    citation_id: int
    title: str
    relative_path: str
    text: str
    relevance_score: float
    heading: str = ""

    def to_dict(self) -> dict:
        return {
            "citation_id": self.citation_id,
            "title": self.title,
            "relative_path": self.relative_path,
            "text": self.text,
            "relevance_score": self.relevance_score,
            "heading": self.heading,
        }


class EvidenceSelector:
    """Select coherent sections/passages and validate grounded answers."""

    def __init__(
        self,
        max_passages: int = 5,
        max_passage_chars: int = 2600,
        max_total_chars: int = 9000,
        minimum_relevance: float = 0.05,
        minimum_claim_support: float = 0.20,
        context_window: int = 2,
    ):
        self.max_passages = max_passages
        self.max_passage_chars = max_passage_chars
        self.max_total_chars = max_total_chars
        self.minimum_relevance = minimum_relevance
        self.minimum_claim_support = minimum_claim_support
        self.context_window = max(0, context_window)

    @staticmethod
    def _record_content(record) -> str:
        """Extract content from a Source object or dictionary."""
        if isinstance(record, dict):
            content = record.get("body")
            if content is None:
                content = record.get("content", "")
        else:
            content = getattr(record, "content", "")

        if isinstance(content, list):
            content = "\n".join(str(item) for item in content)

        return str(content or "").strip()

    @staticmethod
    def _record_value(record, key: str, default=""):
        if isinstance(record, dict):
            return record.get(key, default)

        return getattr(record, key, default)

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        """Split text into sentences for answer validation."""
        cleaned = str(text or "").strip()
        if not cleaned:
            return []

        return [
            part.strip()
            for part in SENTENCE_PATTERN.split(cleaned)
            if part.strip()
        ]

    @staticmethod
    def _split_blocks(text: str) -> list[str]:
        """Split Markdown into coherent paragraphs, lists, and fenced code blocks."""
        cleaned = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
        lines = cleaned.split("\n")

        blocks = []
        current = []
        in_fence = False
        fence_marker = None

        def flush():
            nonlocal current
            if current:
                block = "\n".join(current).strip()
                if block:
                    blocks.append(block)
                current = []

        for line in lines:
            fence_match = FENCE_PATTERN.match(line)

            if fence_match:
                marker = fence_match.group(1)

                if not in_fence:
                    flush()
                    in_fence = True
                    fence_marker = marker[0]
                    current.append(line)
                    continue

                if marker[0] == fence_marker:
                    current.append(line)
                    flush()
                    in_fence = False
                    fence_marker = None
                    continue

            if in_fence:
                current.append(line)
                continue

            if not line.strip():
                flush()
                continue

            current.append(line.rstrip())

        flush()
        return blocks

    @staticmethod
    def _is_code_block(text: str) -> bool:
        lines = str(text or "").strip().splitlines()
        return bool(lines and FENCE_PATTERN.match(lines[0]))

    @staticmethod
    def _record_relevance(query_tokens: set[str], record) -> float:
        """Score note-level relevance using title, path, headings, and tags."""
        if not query_tokens:
            return 0.0

        title = str(EvidenceSelector._record_value(record, "title", ""))
        path = str(EvidenceSelector._record_value(record, "relative_path", ""))
        tags = EvidenceSelector._record_value(record, "tags", [])
        headings = EvidenceSelector._record_value(record, "headings", [])

        title_tokens = set(tokenize(title))
        path_tokens = set(tokenize(path))

        tags_text = " ".join(str(t) for t in tags) if isinstance(tags, list) else str(tags)
        headings_text = (
            " ".join(str(h) for h in headings)
            if isinstance(headings, list)
            else str(headings)
        )

        tag_tokens = set(tokenize(tags_text))
        heading_tokens = set(tokenize(headings_text))

        denominator = len(query_tokens)

        return (
            0.55 * len(query_tokens & title_tokens) / denominator
            + 0.20 * len(query_tokens & path_tokens) / denominator
            + 0.10 * len(query_tokens & tag_tokens) / denominator
            + 0.15 * len(query_tokens & heading_tokens) / denominator
        )

    @staticmethod
    def _truncate_passage(text: str, maximum: int) -> str:
        text = text.strip()
        if len(text) <= maximum:
            return text
        truncated = text[:maximum].rsplit(" ", 1)[0].strip()
        return truncated + "..."

    def _filter_relevant_sources(
        self,
        query_tokens: set[str],
        sources: list,
    ) -> list:
        """
        Keep only sources that are genuinely relevant to the query so unrelated
        notes never leak into the prompt context.
        """
        if len(sources) <= 1:
            return sources

        scored: list[tuple[float, object]] = []
        for source in sources:
            retrieval_score = float(
                self._record_value(source, "score", 0.0) or 0.0
            )
            record_rel = self._record_relevance(query_tokens, source)
            content = self._record_content(source)
            content_tokens = set(tokenize(content))
            content_cov = (
                len(query_tokens & content_tokens) / len(query_tokens)
                if query_tokens
                else 0.0
            )
            semantic_score = float(
                self._record_value(source, "semantic_score", 0.0) or 0.0
            )

            combined = (
                retrieval_score * 0.55
                + record_rel * 0.25
                + content_cov * 0.20
                + semantic_score * 0.15
            )
            scored.append((combined, source))

        top_combined = max(score for score, _ in scored)
        top_source = scored[0][1]
        top_title_cov = self._record_relevance(query_tokens, top_source)

        # If the #1 note already matches the title strongly, enforce a stricter bar
        # on secondary notes so off-topic notes don't dilute a targeted question.
        rel_cutoff = 0.42 if top_title_cov >= 0.45 else 0.28

        kept = []
        for combined, source in scored:
            if source is top_source or combined >= top_combined * rel_cutoff:
                kept.append(source)

        return kept

    def _extract_note_passages(
        self,
        query_tokens: set[str],
        source,
        citation_id: int,
        title: str,
        relative_path: str,
        content: str,
        retrieval_score: float,
        record_relevance: float,
    ) -> list[dict]:
        """
        Extract coherent passages for a single note:
        - If the entire note fits within max_passage_chars and is strongly relevant,
          return the complete note as one unified passage.
        - Otherwise, rank Markdown sections (combining heading structure,
          query coverage, and semantic matched_chunks) and merge contiguous
          block windows without splitting explanations from code blocks.
        """
        if len(content) <= self.max_passage_chars and (
            record_relevance >= 0.30 or retrieval_score >= 0.35
        ):
            content_tokens = set(tokenize(content))
            coverage = (
                len(query_tokens & content_tokens) / len(query_tokens)
                if query_tokens
                else 0.0
            )
            if coverage > 0 or record_relevance >= 0.30:
                score = (
                    0.45 * coverage
                    + 0.30 * record_relevance
                    + 0.25 * min(1.0, max(0.0, retrieval_score))
                )
                return [{
                    "citation_id": citation_id,
                    "title": title,
                    "relative_path": relative_path,
                    "text": content,
                    "heading": "",
                    "score": max(score, 0.20),
                }]

        matched_chunks = self._record_value(source, "matched_chunks", []) or []
        chunk_heading_scores: dict[str, float] = {}
        for chunk in matched_chunks:
            if isinstance(chunk, dict):
                h = str(chunk.get("heading", ""))
                s = float(chunk.get("score", 0.0))
                if s > chunk_heading_scores.get(h, 0.0):
                    chunk_heading_scores[h] = s

        sections = split_markdown_sections(content)
        if not sections:
            sections = [("", content)]

        section_candidates: list[dict] = []
        for heading, section_text in sections:
            section_tokens = set(tokenize(section_text))
            heading_tokens = set(tokenize(heading))

            lexical_cov = (
                len(query_tokens & (section_tokens | heading_tokens))
                / len(query_tokens)
                if query_tokens
                else 0.0
            )
            sem_chunk_score = max(0.0, chunk_heading_scores.get(heading, 0.0))

            if lexical_cov == 0 and sem_chunk_score < 0.25 and record_relevance < 0.30:
                continue

            if len(section_text) <= self.max_passage_chars:
                passage_text = section_text
            else:
                passage_text = self._best_contiguous_window(
                    query_tokens=query_tokens,
                    section_text=section_text,
                )

            if not passage_text:
                continue

            score = (
                0.40 * lexical_cov
                + 0.25 * sem_chunk_score
                + 0.20 * record_relevance
                + 0.15 * min(1.0, max(0.0, retrieval_score))
            )
            if score >= self.minimum_relevance:
                section_candidates.append({
                    "citation_id": citation_id,
                    "title": title,
                    "relative_path": relative_path,
                    "text": passage_text,
                    "heading": heading,
                    "score": score,
                })

        section_candidates.sort(key=lambda item: item["score"], reverse=True)
        return section_candidates[:2]

    def _best_contiguous_window(
        self,
        query_tokens: set[str],
        section_text: str,
    ) -> str:
        """Select and merge the best contiguous block window within a long section."""
        blocks = self._split_blocks(section_text)
        if not blocks:
            return ""

        best_idx = 0
        best_score = -1.0
        for idx, block in enumerate(blocks):
            block_tokens = set(tokenize(block))
            cov = (
                len(query_tokens & block_tokens) / len(query_tokens)
                if query_tokens
                else 0.0
            )
            if cov > best_score:
                best_score = cov
                best_idx = idx

        start = max(0, best_idx - self.context_window)
        end = min(len(blocks), best_idx + self.context_window + 1)

        # Expand window while staying under max_passage_chars so explanations stay whole.
        merged = "\n\n".join(blocks[start:end])
        while end < len(blocks) and len(merged) + len(blocks[end]) + 2 <= self.max_passage_chars:
            end += 1
            merged = "\n\n".join(blocks[start:end])

        return self._truncate_passage(merged, self.max_passage_chars)

    def select(
        self,
        query: str,
        sources: list,
    ) -> list[EvidencePassage]:
        """Select coherent, relevant passages from retrieved notes."""
        query_tokens = set(tokenize(query))

        if not query_tokens or not sources:
            return []

        filtered_sources = self._filter_relevant_sources(query_tokens, sources)
        candidates: list[dict] = []

        for source in filtered_sources:
            content = self._record_content(source)
            if not content:
                continue

            title = str(self._record_value(source, "title", ""))
            relative_path = str(self._record_value(source, "relative_path", ""))
            citation_id = int(self._record_value(source, "citation_id", 0))
            retrieval_score = float(
                self._record_value(source, "score", 0.0) or 0.0
            )
            record_relevance = self._record_relevance(query_tokens, source)

            note_passages = self._extract_note_passages(
                query_tokens=query_tokens,
                source=source,
                citation_id=citation_id,
                title=title,
                relative_path=relative_path,
                content=content,
                retrieval_score=retrieval_score,
                record_relevance=record_relevance,
            )
            candidates.extend(note_passages)

        candidates.sort(key=lambda item: item["score"], reverse=True)

        selected: list[EvidencePassage] = []
        seen: set[tuple[int, str]] = set()
        used_chars = 0

        for candidate in candidates:
            text = self._truncate_passage(
                candidate["text"],
                self.max_passage_chars,
            )
            identity = (candidate["citation_id"], text.casefold())

            if identity in seen or not text:
                continue

            required_chars = len(text)
            if used_chars + required_chars > self.max_total_chars and selected:
                continue

            selected.append(
                EvidencePassage(
                    citation_id=candidate["citation_id"],
                    title=candidate["title"],
                    relative_path=candidate["relative_path"],
                    text=text,
                    relevance_score=candidate["score"],
                    heading=candidate.get("heading", ""),
                )
            )

            seen.add(identity)
            used_chars += required_chars

            if len(selected) >= self.max_passages:
                break

        return selected

    @staticmethod
    def _claim_support_score(
        claim: str,
        evidence: list[EvidencePassage],
    ) -> float:
        """Estimate stem-aware lexical overlap between a claim and evidence."""
        claim_tokens = {_stem_token(t) for t in tokenize(claim)}
        if not claim_tokens:
            return 1.0

        evidence_tokens: set[str] = set()
        for passage in evidence:
            evidence_tokens.update(_stem_token(t) for t in tokenize(passage.text))
            evidence_tokens.update(_stem_token(t) for t in tokenize(passage.title))

        if not evidence_tokens:
            return 0.0

        overlap = claim_tokens & evidence_tokens
        return len(overlap) / len(claim_tokens)

    def validate_answer(
        self,
        answer: str,
        evidence: list[EvidencePassage],
    ) -> tuple[bool, list[str]]:
        """
        Verify that the generated answer is broadly grounded in the evidence.

        Uses stem-aware token overlap and ignores meta/hedging statements so
        natural paraphrased summaries are not erroneously discarded.
        """
        cleaned_answer = str(answer or "").strip()
        if not cleaned_answer or not evidence:
            return False, [cleaned_answer] if cleaned_answer else []

        claims = self._split_sentences(cleaned_answer)
        unsupported: list[str] = []
        substantive_count = 0

        for claim in claims:
            stripped = claim.strip()
            lowered = stripped.casefold()
            if not stripped:
                continue
            if any(lowered.startswith(prefix) for prefix in META_SENTENCE_PREFIXES):
                continue
            if len(tokenize(stripped)) < 4:
                continue

            substantive_count += 1
            support = self._claim_support_score(stripped, evidence)
            if support < self.minimum_claim_support:
                unsupported.append(stripped)

        if substantive_count == 0:
            overall = self._claim_support_score(cleaned_answer, evidence)
            return overall >= self.minimum_claim_support, ([] if overall >= self.minimum_claim_support else [cleaned_answer])

        # Allow minor paraphrasing in up to half of sentences if overall answer is grounded.
        overall_support = self._claim_support_score(cleaned_answer, evidence)
        is_supported = (
            overall_support >= self.minimum_claim_support
            and len(unsupported) <= max(1, substantive_count // 2)
        )
        return is_supported, unsupported

    @staticmethod
    def format_evidence(
        evidence: list[EvidencePassage],
    ) -> str:
        """Format complete passages for the language model."""
        if not evidence:
            return "No usable evidence passages were found."

        sections = []

        for passage in evidence:
            heading_line = (
                f"Section: {passage.heading}\n"
                if passage.heading
                else ""
            )
            sections.append(
                f"[SOURCE {passage.citation_id}]\n"
                f"Title: {passage.title}\n"
                f"Path: {passage.relative_path}\n"
                f"{heading_line}"
                f"Passage:\n{passage.text}"
            )

        return "\n\n---\n\n".join(sections)

    def select_broad(
        self,
        query: str,
        sources: list,
    ) -> list[EvidencePassage]:
        """Return full note content for broad/critique queries.

        Unlike ``select()``, this bypasses the strict lexical relevance filter
        so the LLM receives all retrieved sources as evidence to synthesise
        an assessment across topics.  Each source contributes at most one
        passage (up to max_passage_chars) so the total stays within budget.
        """
        passages: list[EvidencePassage] = []
        used_chars = 0

        for source in sources:
            content = self._record_content(source)
            if not content:
                continue

            title = str(self._record_value(source, "title", ""))
            relative_path = str(self._record_value(source, "relative_path", ""))
            citation_id = int(self._record_value(source, "citation_id", 0))
            retrieval_score = float(self._record_value(source, "score", 0.0) or 0.0)

            text = self._truncate_passage(content, self.max_passage_chars)
            if not text:
                continue

            if used_chars + len(text) > self.max_total_chars and passages:
                # Allow at least one more passage even if slightly over budget.
                break

            passages.append(
                EvidencePassage(
                    citation_id=citation_id,
                    title=title,
                    relative_path=relative_path,
                    text=text,
                    relevance_score=retrieval_score,
                    heading="",
                )
            )
            used_chars += len(text)

            if len(passages) >= self.max_passages * 2:
                break

        return passages

    @staticmethod
    def fallback_answer(
        evidence: list[EvidencePassage],
    ) -> str:
        """Return complete source passages when an answer cannot be verified."""
        if not evidence:
            return (
                "I couldn't find enough evidence in your notes "
                "to answer that question."
            )

        lines = [
            "I couldn't generate a fully verified summary. "
            "Here are the most relevant passages from your notes:"
        ]

        for passage in evidence[:3]:
            lines.append(
                f"**{passage.title}** "
                f"({passage.relative_path})\n"
                f"{passage.text}\n"
                f"[{passage.citation_id}]"
            )

        return "\n\n".join(lines)
