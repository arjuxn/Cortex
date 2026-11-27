"""Local Ollama assistant with context-preserving evidence and streaming."""

from dataclasses import dataclass, field
from typing import Iterator
import json
import re
import time

import requests

from .retrieval import HybridRetriever, extract_query_terms
from .evidence import EvidenceSelector, EvidencePassage


class AssistantError(Exception):
    """Raised when the local assistant cannot complete a request."""


@dataclass
class Source:
    """A note retrieved from the knowledge base."""

    citation_id: int
    title: str
    relative_path: str
    score: float
    content: str = ""
    semantic_score: float = 0.0
    keyword_score: float = 0.0
    graph_score: float = 0.0
    graph_reasons: list[str] = field(default_factory=list)
    matched_chunks: list[dict] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "citation_id": self.citation_id,
            "title": self.title,
            "relative_path": self.relative_path,
            "score": self.score,
            "content": self.content,
            "semantic_score": self.semantic_score,
            "keyword_score": self.keyword_score,
            "graph_score": self.graph_score,
            "graph_reasons": self.graph_reasons,
            "matched_chunks": self.matched_chunks,
            "tags": self.tags,
        }


@dataclass
class AssistantResponse:
    """Structured response returned by the assistant."""

    query: str
    answer: str
    sources: list[Source] = field(default_factory=list)
    evidence: list[EvidencePassage] = field(default_factory=list)
    model: str = ""
    elapsed_seconds: float = 0.0

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "answer": self.answer,
            "sources": [
                source.to_dict()
                for source in self.sources
            ],
            "evidence": [
                passage.to_dict()
                for passage in self.evidence
            ],
            "model": self.model,
            "elapsed_seconds": self.elapsed_seconds,
        }


# ---------------------------------------------------------------------------
# Query intent classification
# ---------------------------------------------------------------------------

_CRITIQUE_QUERY_SIGNALS = {
    "critique", "judge", "assess", "evaluate", "review", "feedback",
    "quality", "strength", "weakness", "gap",
}

_BROAD_QUERY_PHRASES = {
    "across my notes",
    "all my notes",
    "my whole vault",
    "in my vault",
    "main themes",
    "common themes",
    "compare my notes",
}


def _is_critique_query(query: str) -> bool:
    """Return true only when the person explicitly asks to evaluate notes."""
    tokens = set(extract_query_terms(query))
    return bool(tokens & _CRITIQUE_QUERY_SIGNALS)


def _is_broad_query(query: str) -> bool:
    """Return true when the person explicitly requests a vault-wide synthesis."""
    normalized = " ".join(query.casefold().split())
    return _is_critique_query(query) or any(
        phrase in normalized for phrase in _BROAD_QUERY_PHRASES
    )


class LocalAssistant:
    """Answer questions using coherent evidence extracted from local notes."""

    SYSTEM_PROMPT = """
You are a personal knowledge assistant for an Obsidian vault.
Answer the user's question clearly and concisely using ONLY the supplied note passages.

Rules:
- Rely strictly on the supplied evidence; do not invent details, causes, dates, or fixes.
- If the notes do not mention something, say so plainly.
- Ignore unrelated passages if any appear.
- Cite facts inline using [1], [2], etc. matching the supplied [SOURCE N] IDs.
- Respond directly in natural prose (2 to 5 sentences for brief questions).
""".strip()

    CRITIQUE_SYSTEM_PROMPT = """
You are a knowledge-base critic reviewing an Obsidian vault for a student or developer.
You have been given passages from their notes. Write a candid, structured critique.

Rules:
- Judge depth, structure, coverage, and practical clarity of the notes provided.
- Call out specific strengths and gaps you can observe from the passages.
- Cite note titles inline using [1], [2], etc.
- Be direct — the user wants honest feedback, not flattery.
- Do NOT invent topics not present in the evidence.
""".strip()

    def __init__(
        self,
        retriever: HybridRetriever,
        model: str = "qwen3:4b",
        ollama_url: str = "http://localhost:11434",
        top_k: int = 5,
        timeout: int = 180,
        max_context_chars: int = 14000,
        max_note_chars: int = 4500,
        temperature: float = 0.1,
        evidence_selector: EvidenceSelector | None = None,
    ):
        self.retriever = retriever
        self.model = model
        self.ollama_url = ollama_url.rstrip("/")
        self.top_k = top_k
        self.timeout = timeout
        self.max_context_chars = max_context_chars
        self.max_note_chars = max_note_chars
        self.temperature = temperature

        self.evidence_selector = (
            evidence_selector or EvidenceSelector()
        )

    @staticmethod
    def _get_note_content(record: dict) -> str:
        """Extract readable content from a retrieved note."""
        content = record.get("body")
        if content is None:
            content = record.get("content", "")

        if isinstance(content, list):
            content = "\n".join(str(item) for item in content)

        return str(content or "").strip()

    @staticmethod
    def _contextualize_query(
        query: str,
        history: list[dict] | None,
    ) -> str:
        """
        Enrich short follow-up questions (e.g. 'how did we fix it?') with
        salient topic terms from recent user turns so retrieval stays on topic.
        """
        if not history:
            return query

        query_terms = extract_query_terms(query)
        pronouns = {"it", "this", "that", "they", "those", "them"}
        raw_words = set(query.casefold().split())

        needs_context = len(query_terms) <= 2 or bool(raw_words & pronouns)
        if not needs_context:
            return query

        prior_terms: list[str] = []
        for turn in reversed(history[-4:]):
            if turn.get("role") == "user" and turn.get("content"):
                for term in extract_query_terms(str(turn["content"])):
                    if term not in query_terms and term not in prior_terms:
                        prior_terms.append(term)
                if prior_terms:
                    break

        if not prior_terms:
            return query

        return f"{query} {' '.join(prior_terms[:4])}"

    def _prepare_sources(
        self,
        records: list[dict],
    ) -> list[Source]:
        """Convert retrieved records into bounded source objects."""
        sources = []
        used_chars = 0

        for record in records:
            content = self._get_note_content(record)
            if not content:
                continue

            remaining = self.max_context_chars - used_chars
            if remaining <= 0:
                break

            content = content[:min(self.max_note_chars, remaining)]

            source = Source(
                citation_id=len(sources) + 1,
                title=str(
                    record.get("title")
                    or record.get("relative_path")
                    or "Untitled note"
                ),
                relative_path=str(record.get("relative_path", "")),
                score=float(record.get("score", 0.0)),
                content=content,
                semantic_score=float(record.get("semantic_score", 0.0)),
                keyword_score=float(record.get("keyword_score", 0.0)),
                graph_score=float(record.get("graph_score", 0.0)),
                graph_reasons=list(record.get("graph_reasons", [])),
                matched_chunks=list(record.get("matched_chunks", [])),
                tags=[str(t) for t in record.get("tags", [])],
            )

            sources.append(source)
            used_chars += len(content)

        return sources

    def _select_evidence(
        self,
        query: str,
        sources: list[Source],
        broad: bool = False,
    ) -> list[EvidencePassage]:
        if broad:
            # For broad/critique queries pass sources directly as evidence
            # (full note content up to passage limit) so the LLM sees everything.
            return self.evidence_selector.select_broad(query=query, sources=sources)
        return self.evidence_selector.select(query=query, sources=sources)

    @staticmethod
    def _coerce_evidence(items: list) -> list[EvidencePassage]:
        """Accept evidence objects, Source objects, and dictionaries."""
        evidence = []

        for item in items:
            if isinstance(item, EvidencePassage):
                evidence.append(item)
                continue

            if isinstance(item, Source):
                evidence.append(
                    EvidencePassage(
                        citation_id=item.citation_id,
                        title=item.title,
                        relative_path=item.relative_path,
                        text=item.content,
                        relevance_score=item.score,
                    )
                )
                continue

            if isinstance(item, dict):
                evidence.append(
                    EvidencePassage(
                        citation_id=int(item.get("citation_id", 0)),
                        title=str(item.get("title", "")),
                        relative_path=str(item.get("relative_path", "")),
                        text=str(
                            item.get(
                                "text",
                                item.get("content", item.get("body", "")),
                            )
                        ),
                        relevance_score=float(
                            item.get("relevance_score", item.get("score", 0.0))
                        ),
                        heading=str(item.get("heading", "")),
                    )
                )

        return evidence

    def _format_context(self, sources: list) -> str:
        evidence = self._coerce_evidence(sources)
        return self.evidence_selector.format_evidence(evidence)

    def _build_messages(
        self,
        query: str,
        evidence: list,
        history: list[dict] | None = None,
        broad: bool = False,
        critique: bool = False,
    ) -> list[dict]:
        """Build model messages from complete evidence passages and optional chat history."""
        normalized_evidence = self._coerce_evidence(evidence)
        context = self.evidence_selector.format_evidence(normalized_evidence)

        system_prompt = self.CRITIQUE_SYSTEM_PROMPT if critique else self.SYSTEM_PROMPT

        messages: list[dict] = [
            {
                "role": "system",
                "content": system_prompt,
            }
        ]

        if history:
            for turn in history[-6:]:
                role = turn.get("role")
                content = str(turn.get("content", "")).strip()
                if role in ("user", "assistant") and content:
                    messages.append({
                        "role": role,
                        "content": content[:1200],
                    })

        if critique:
            user_prompt = f"""
Question / Task: {query}

Notes from your vault:
{context}

Write a structured critique referencing the notes above. Use [1], [2], etc. to cite.
""".strip()
        else:
            user_prompt = f"""
Question: {query}

Evidence from notes:
{context}

Answer directly using only the evidence above and cite sources as [1], [2], etc.
""".strip()

        messages.append({
            "role": "user",
            "content": user_prompt,
        })

        return messages

    @staticmethod
    def _clean_answer(answer: str) -> str:
        """Remove exposed reasoning tags (including orphan </think>) and whitespace."""
        if not isinstance(answer, str):
            return ""

        answer = answer.strip()

        answer = re.sub(
            r"<think>.*?</think>",
            "",
            answer,
            flags=re.DOTALL | re.IGNORECASE,
        )

        # Some Ollama + Qwen3 versions omit the opening <think> tag and emit
        # only a closing </think> after the reasoning block.
        if re.search(r"</think>", answer, flags=re.IGNORECASE):
            answer = re.split(
                r"</think>",
                answer,
                flags=re.IGNORECASE,
            )[-1]

        if re.search(r"<think>", answer, flags=re.IGNORECASE):
            answer = re.split(
                r"<think>",
                answer,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0]

        answer = re.sub(
            r"</?think>",
            "",
            answer,
            flags=re.IGNORECASE,
        )

        return answer.strip()

    @staticmethod
    def _validate_citations(
        answer: str,
        sources: list[Source],
    ) -> str:
        """Remove citation IDs that do not exist in retrieved sources."""
        valid_ids = {source.citation_id for source in sources}

        def replace_citation(match):
            citation_id = int(match.group(1))
            if citation_id in valid_ids:
                return match.group(0)
            return ""

        return re.sub(r"\[(\d+)\]", replace_citation, answer).strip()

    def _generate(
        self,
        messages: list[dict],
    ) -> str:
        """Generate an answer using the local Ollama server."""
        endpoint = f"{self.ollama_url}/api/chat"

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": 1200,
            },
        }

        try:
            response = requests.post(
                endpoint,
                json=payload,
                timeout=self.timeout,
            )
            response.raise_for_status()

        except requests.exceptions.ConnectionError as error:
            raise AssistantError(
                "Could not connect to Ollama. "
                "Make sure Ollama is installed and running."
            ) from error

        except requests.exceptions.Timeout as error:
            raise AssistantError(
                f"Ollama request timed out after {self.timeout} seconds."
            ) from error

        except requests.exceptions.HTTPError as error:
            details = response.text[:1000]
            raise AssistantError(
                f"Ollama returned an HTTP error: {error}. {details}"
            ) from error

        except requests.exceptions.RequestException as error:
            raise AssistantError(
                f"Could not complete Ollama request: {error}"
            ) from error

        try:
            data = response.json()
            message = data.get("message", {})
            answer = message.get("content", "")
        except (ValueError, AttributeError, TypeError) as error:
            raise AssistantError(
                "Ollama returned an unexpected response format."
            ) from error

        if not isinstance(answer, str):
            answer = ""

        answer = self._clean_answer(answer)

        if not answer:
            thinking = message.get("thinking", "")
            done_reason = data.get("done_reason", "unknown")
            thinking_info = (
                " The model returned a separate thinking field."
                if thinking
                else ""
            )
            raise AssistantError(
                "Ollama returned an empty final answer."
                f"{thinking_info} "
                f"Generation finish reason: {done_reason}."
            )

        return answer

    def _generate_stream(
        self,
        messages: list[dict],
    ) -> Iterator[str]:
        """Stream tokens from the local Ollama server.

        Buffers and suppresses any <think>…</think> blocks that qwen3
        emits before the actual answer, then yields only the answer tokens.
        The full accumulated answer (after think-stripping) is returned via
        the final ``StopIteration`` value so callers can retrieve it with
        ``yield from`` / ``send`` if needed.
        """
        endpoint = f"{self.ollama_url}/api/chat"

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": self.temperature,
                "num_predict": 1200,
            },
        }

        try:
            with requests.post(
                endpoint,
                json=payload,
                timeout=self.timeout,
                stream=True,
            ) as response:
                response.raise_for_status()

                buffering_think = False
                pre_buffer = ""

                for line in response.iter_lines(decode_unicode=True):
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    delta = chunk.get("message", {}).get("content", "")
                    if delta:
                        if buffering_think:
                            pre_buffer += delta
                            if "</think>" in pre_buffer.casefold():
                                parts = re.split(
                                    r"</think>",
                                    pre_buffer,
                                    flags=re.IGNORECASE,
                                )
                                after = parts[-1].lstrip()
                                buffering_think = False
                                pre_buffer = ""
                                if after:
                                    yield after
                        elif "<think>" in delta.casefold():
                            buffering_think = True
                            before = re.split(
                                r"<think>",
                                delta,
                                maxsplit=1,
                                flags=re.IGNORECASE,
                            )[0]
                            if before:
                                yield before
                            pre_buffer = delta[len(before):]
                        else:
                            yield delta

                    if chunk.get("done"):
                        # If still in think-buffer when done, try to extract remainder.
                        if buffering_think and pre_buffer:
                            cleaned = self._clean_answer(pre_buffer)
                            if cleaned:
                                yield cleaned
                        break

        except requests.exceptions.ConnectionError as error:
            raise AssistantError(
                "Could not connect to Ollama. "
                "Make sure Ollama is installed and running."
            ) from error
        except requests.exceptions.Timeout as error:
            raise AssistantError(
                f"Ollama request timed out after {self.timeout} seconds."
            ) from error
        except requests.exceptions.RequestException as error:
            raise AssistantError(
                f"Could not complete Ollama request: {error}"
            ) from error

    def _retrieve_sources_and_evidence(
        self,
        query: str,
        top_k: int | None = None,
        folder: str | None = None,
        history: list[dict] | None = None,
        use_semantic: bool = True,
        use_keyword: bool = True,
        use_graph: bool = True,
        broad: bool = False,
    ) -> tuple[list[Source], list[EvidencePassage]]:
        retrieval_query = self._contextualize_query(query, history)

        # Broad/critique queries need more sources to survey the topic space.
        effective_top_k = (top_k or self.top_k)
        if broad:
            effective_top_k = max(effective_top_k, 10)

        try:
            records = self.retriever.search(
                query=retrieval_query,
                top_k=effective_top_k,
                folder=folder,
                use_semantic=use_semantic,
                use_keyword=use_keyword,
                use_graph=use_graph,
            )
        except Exception as error:
            raise AssistantError(
                f"Knowledge retrieval failed: {error}"
            ) from error

        sources = self._prepare_sources(records)
        if not sources:
            return [], []

        evidence = self._select_evidence(retrieval_query, sources, broad=broad)
        return sources, evidence

    def ask(
        self,
        query: str,
        top_k: int | None = None,
        folder: str | None = None,
        history: list[dict] | None = None,
        use_semantic: bool = True,
        use_keyword: bool = True,
        use_graph: bool = True,
    ) -> AssistantResponse:
        query = query.strip()
        if not query:
            raise ValueError("Question cannot be empty.")

        started_at = time.perf_counter()
        broad = _is_broad_query(query)
        critique = _is_critique_query(query)

        sources, evidence = self._retrieve_sources_and_evidence(
            query=query,
            top_k=top_k,
            folder=folder,
            history=history,
            use_semantic=use_semantic,
            use_keyword=use_keyword,
            use_graph=use_graph,
            broad=broad,
        )

        if not sources:
            return AssistantResponse(
                query=query,
                answer=(
                    "I couldn't find relevant information in your "
                    "Obsidian notes to answer this question."
                ),
                sources=[],
                evidence=[],
                model=self.model,
                elapsed_seconds=time.perf_counter() - started_at,
            )

        if not evidence:
            return AssistantResponse(
                query=query,
                answer=(
                    "I found related notes, but couldn't extract "
                    "specific evidence that answers your question."
                ),
                sources=sources,
                evidence=[],
                model=self.model,
                elapsed_seconds=time.perf_counter() - started_at,
            )

        messages = self._build_messages(
            query=query,
            evidence=evidence,
            history=history,
            broad=broad,
            critique=critique,
        )

        answer = self._generate(messages)
        answer = self._validate_citations(answer, sources)

        # Critiques evaluate the supplied notes rather than restating them, so
        # claim-level lexical grounding is intentionally lower. A summary is
        # still a normal evidence-grounded answer and must be validated.
        if not critique:
            supported, _ = self.evidence_selector.validate_answer(answer, evidence)
            if not supported or not answer:
                answer = self.evidence_selector.fallback_answer(evidence)

        return AssistantResponse(
            query=query,
            answer=answer,
            sources=sources,
            evidence=evidence,
            model=self.model,
            elapsed_seconds=time.perf_counter() - started_at,
        )

    def ask_stream(
        self,
        query: str,
        top_k: int | None = None,
        folder: str | None = None,
        history: list[dict] | None = None,
        use_semantic: bool = True,
        use_keyword: bool = True,
        use_graph: bool = True,
    ) -> Iterator[dict]:
        """Yield structured events for streaming chat responses.

        Events emitted (in order):
        - ``status``   {"phase": "retrieving" | "generating"}
        - ``sources``  {"sources": [...], "evidence": [...]}
        - ``token``    {"token": "<delta>"}   (one per LLM chunk, think-stripped)
        - ``done``     {"answer": "<full cleaned answer>", "model": "...", "elapsed_seconds": N}
        - ``error``    {"message": "..."}     (only on failure)

        The ``done.answer`` field always contains the final cleaned answer
        identical to what was streamed token-by-token so the UI can safely
        replace its streaming buffer with this canonical value.
        """
        query = query.strip()
        if not query:
            yield {"event": "error", "data": {"message": "Question cannot be empty."}}
            return

        started_at = time.perf_counter()
        broad = _is_broad_query(query)
        critique = _is_critique_query(query)
        yield {"event": "status", "data": {"phase": "retrieving"}}

        try:
            sources, evidence = self._retrieve_sources_and_evidence(
                query=query,
                top_k=top_k,
                folder=folder,
                history=history,
                use_semantic=use_semantic,
                use_keyword=use_keyword,
                use_graph=use_graph,
                broad=broad,
            )
        except Exception as error:
            yield {"event": "error", "data": {"message": str(error)}}
            return

        yield {
            "event": "sources",
            "data": {
                "sources": [s.to_dict() for s in sources],
                "evidence": [e.to_dict() for e in evidence],
            },
        }

        if not sources:
            msg = (
                "I couldn't find relevant information in your "
                "Obsidian notes to answer this question."
            )
            yield {"event": "token", "data": {"token": msg}}
            yield {
                "event": "done",
                "data": {
                    "answer": msg,
                    "model": self.model,
                    "elapsed_seconds": time.perf_counter() - started_at,
                },
            }
            return

        if not evidence:
            msg = (
                "I found related notes, but couldn't extract "
                "specific evidence that answers your question."
            )
            yield {"event": "token", "data": {"token": msg}}
            yield {
                "event": "done",
                "data": {
                    "answer": msg,
                    "model": self.model,
                    "elapsed_seconds": time.perf_counter() - started_at,
                },
            }
            return

        yield {"event": "status", "data": {"phase": "generating"}}
        messages = self._build_messages(
            query=query,
            evidence=evidence,
            history=history,
            broad=broad,
            critique=critique,
        )

        # Accumulate only the post-think answer tokens (think-stripping happens
        # inside _generate_stream so every yielded token is already clean).
        streamed_answer = ""
        try:
            for delta in self._generate_stream(messages):
                streamed_answer += delta
                yield {"event": "token", "data": {"token": delta}}
        except AssistantError as error:
            yield {"event": "error", "data": {"message": str(error)}}
            return

        # Apply a final clean pass to catch any stray tags that weren't caught
        # mid-stream (e.g. a lone <think> at a chunk boundary).
        final_answer = self._clean_answer(streamed_answer)
        final_answer = self._validate_citations(final_answer, sources)

        # Streaming must uphold the same grounded-answer contract as ask().
        # Only explicit critiques are exempt for the same reason as ask().
        if not critique:
            supported, _ = self.evidence_selector.validate_answer(
                final_answer,
                evidence,
            )
            if not supported:
                final_answer = self.evidence_selector.fallback_answer(evidence)

        # If streaming produced nothing at all (edge case), use fallback.
        if not final_answer:
            final_answer = self.evidence_selector.fallback_answer(evidence)

        yield {
            "event": "done",
            "data": {
                "answer": final_answer,
                "model": self.model,
                "elapsed_seconds": time.perf_counter() - started_at,
            },
        }
