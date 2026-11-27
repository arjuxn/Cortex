"""Local semantic embeddings with section-aware chunking and incremental updates."""

from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from typing import Any
import json
import os
import re
import shutil

import numpy as np


DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SCHEMA_VERSION = 2

HEADING_LINE_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
FENCE_LINE_RE = re.compile(r"^\s*(```+|~~~+)")


class EmbeddingError(Exception):
    """Raised when embedding generation or loading fails."""


def split_markdown_sections(body: str) -> list[tuple[str, str]]:
    """
    Split Markdown body into (heading_breadcrumb, section_text) pairs.

    Preserves fenced code blocks cleanly without misinterpreting `#` comments
    inside code blocks as Markdown headings.
    """
    text = str(body or "").replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")

    sections: list[tuple[str, str]] = []
    heading_stack: list[tuple[int, str]] = []
    current_lines: list[str] = []
    in_fence = False
    fence_char = ""

    def current_breadcrumb() -> str:
        return " > ".join(title for _, title in heading_stack)

    def flush() -> None:
        nonlocal current_lines
        content = "\n".join(current_lines).strip()
        if content:
            sections.append((current_breadcrumb(), content))
        current_lines = []

    for line in lines:
        fence_match = FENCE_LINE_RE.match(line)
        if fence_match:
            marker_char = fence_match.group(1)[0]
            if not in_fence:
                in_fence = True
                fence_char = marker_char
            elif marker_char == fence_char:
                in_fence = False
                fence_char = ""
            current_lines.append(line)
            continue

        if not in_fence:
            heading_match = HEADING_LINE_RE.match(line)
            if heading_match:
                flush()
                level = len(heading_match.group(1))
                heading_title = heading_match.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, heading_title))
                current_lines.append(line)
                continue

        current_lines.append(line)

    flush()
    return sections


def _split_blocks_preserving_code(text: str) -> list[str]:
    """Split text into blank-line-separated blocks while keeping fenced code intact."""
    lines = text.split("\n")
    blocks: list[str] = []
    current: list[str] = []
    in_fence = False
    fence_char = ""

    def flush() -> None:
        nonlocal current
        block = "\n".join(current).strip()
        if block:
            blocks.append(block)
        current = []

    for line in lines:
        fence_match = FENCE_LINE_RE.match(line)
        if fence_match:
            marker_char = fence_match.group(1)[0]
            if not in_fence:
                flush()
                in_fence = True
                fence_char = marker_char
                current.append(line)
                continue
            if marker_char == fence_char:
                current.append(line)
                flush()
                in_fence = False
                fence_char = ""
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


def chunk_note_record(
    record: dict,
    max_words: int = 200,
    overlap_words: int = 35,
) -> list[dict[str, Any]]:
    """
    Split a parsed note into embedding-friendly chunks that fit within MiniLM's
    256-token window while preserving note title and heading context.
    """
    note_id = str(record.get("id", ""))
    title = str(record.get("title", "")).strip()
    relative_path = str(record.get("relative_path", "")).strip()
    content_hash = str(record.get("content_hash", ""))
    body = str(record.get("body", record.get("content", "")) or "").strip()
    tags = [str(tag) for tag in record.get("tags", []) if str(tag).strip()]
    tag_line = f"Tags: {', '.join(tags)}" if tags else ""

    if not body:
        header_only = "\n".join(
            part for part in (f"Title: {title}", tag_line) if part
        )
        if not header_only.strip():
            return []
        return [{
            "id": note_id,
            "title": title,
            "relative_path": relative_path,
            "content_hash": content_hash,
            "heading": "",
            "chunk_index": 0,
            "text": header_only,
            "raw_text": title,
        }]

    sections = split_markdown_sections(body)
    if not sections:
        sections = [("", body)]

    chunks: list[dict[str, Any]] = []
    chunk_index = 0

    for heading, section_text in sections:
        blocks = _split_blocks_preserving_code(section_text)
        if not blocks:
            continue

        grouped_texts: list[str] = []
        current_blocks: list[str] = []
        current_words = 0

        for block in blocks:
            block_words = len(block.split())

            # If a single block exceeds max_words (e.g., huge prose), split by words.
            if block_words > max_words and not FENCE_LINE_RE.match(block):
                if current_blocks:
                    grouped_texts.append("\n\n".join(current_blocks))
                    current_blocks = []
                    current_words = 0

                words = block.split()
                step = max(1, max_words - overlap_words)
                for start in range(0, len(words), step):
                    piece = " ".join(words[start:start + max_words]).strip()
                    if piece:
                        grouped_texts.append(piece)
                    if start + max_words >= len(words):
                        break
                continue

            if current_blocks and current_words + block_words > max_words:
                grouped_texts.append("\n\n".join(current_blocks))
                # Carry trailing short block for light continuity.
                if overlap_words > 0 and len(current_blocks[-1].split()) <= overlap_words:
                    current_blocks = [current_blocks[-1], block]
                    current_words = sum(len(b.split()) for b in current_blocks)
                else:
                    current_blocks = [block]
                    current_words = block_words
            else:
                current_blocks.append(block)
                current_words += block_words

        if current_blocks:
            grouped_texts.append("\n\n".join(current_blocks))

        for raw_chunk in grouped_texts:
            prefix_parts = [f"Title: {title}"] if title else []
            if heading:
                prefix_parts.append(f"Section: {heading}")
            if tag_line and chunk_index == 0:
                prefix_parts.append(tag_line)

            embed_text = "\n".join(prefix_parts + [raw_chunk]).strip()
            chunks.append({
                "id": note_id,
                "title": title,
                "relative_path": relative_path,
                "content_hash": content_hash,
                "heading": heading,
                "chunk_index": chunk_index,
                "text": embed_text,
                "raw_text": raw_chunk,
            })
            chunk_index += 1

    return chunks


class EmbeddingStore:
    def __init__(
        self,
        model_name: str | None = None,
        index_path: str | Path = "data/semantic_index.npz",
        metadata_path: str | Path = "data/semantic_metadata.json",
        device: str | None = None,
    ):
        self.model_name = (
            model_name
            or os.getenv("PKG_EMBEDDING_MODEL")
            or DEFAULT_MODEL
        )

        self.index_path = Path(index_path).expanduser().resolve()
        self.metadata_path = Path(metadata_path).expanduser().resolve()
        self.device = device

        self._model = None
        self.embeddings: np.ndarray | None = None
        self.metadata: list[dict[str, Any]] = []
        self._load_attempted = False

    def _resolve_device(self) -> str:
        if self.device:
            return self.device

        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def _load_model(self):
        if self._model is not None:
            return self._model

        try:
            from sentence_transformers import SentenceTransformer

            device = self._resolve_device()

            try:
                self._model = SentenceTransformer(
                    self.model_name,
                    device=device,
                    local_files_only=True,
                )
            except Exception:
                self._model = SentenceTransformer(
                    self.model_name,
                    device=device,
                )

            return self._model

        except Exception as error:
            raise EmbeddingError(
                f"Could not load embedding model '{self.model_name}': {error}"
            ) from error

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        vectors = np.asarray(vectors, dtype=np.float32)

        if vectors.size == 0:
            return vectors

        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)

        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0

        return vectors / norms

    @staticmethod
    def _record_hash(records: list[dict]) -> str:
        digest = sha256()

        # Deduplicate by path so chunk metadata and note records hash identically
        seen_paths: dict[str, str] = {}
        for record in records:
            path = str(record.get("relative_path", ""))
            content_hash = str(record.get("content_hash", ""))
            if path and path not in seen_paths:
                seen_paths[path] = content_hash

        for path in sorted(seen_paths):
            digest.update(path.encode("utf-8"))
            digest.update(seen_paths[path].encode("utf-8"))

        return digest.hexdigest()

    @staticmethod
    def _text_for_record(record: dict) -> str:
        title = str(record.get("title", ""))
        body = str(record.get("body", record.get("content", "")))

        headings = record.get("headings", [])
        heading_text = " ".join(str(item) for item in headings)

        tags = record.get("tags", [])
        tag_text = " ".join(str(item) for item in tags)

        return "\n".join(
            part for part in (
                title,
                heading_text,
                tag_text,
                body,
            ) if part.strip()
        )

    def _encode_texts(
        self,
        texts: list[str],
        batch_size: int = 32,
        show_progress: bool = False,
    ) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        model = self._load_model()

        try:
            vectors = model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=show_progress,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
        except Exception as error:
            raise EmbeddingError(
                f"Embedding generation failed: {error}"
            ) from error

        return self._normalize(vectors)

    def build(
        self,
        records: list[dict],
        batch_size: int = 32,
        show_progress: bool = False,
    ) -> dict:
        if not records:
            raise EmbeddingError("No note records were provided.")

        chunks: list[dict[str, Any]] = []
        for record in records:
            chunks.extend(chunk_note_record(record))

        if not chunks:
            raise EmbeddingError("All note contents are empty.")

        texts = [chunk["text"] for chunk in chunks]
        self.embeddings = self._encode_texts(
            texts,
            batch_size=batch_size,
            show_progress=show_progress,
        )
        self.metadata = chunks

        self.save()

        return {
            "documents": len(records),
            "chunks": len(self.metadata),
            "dimensions": int(self.embeddings.shape[1]),
            "model": self.model_name,
            "index_path": str(self.index_path),
            "metadata_path": str(self.metadata_path),
        }

    def save_empty_index(self) -> dict:
        """Persist a valid empty index for an empty vault without loading a model."""
        self.embeddings = np.empty((0, 0), dtype=np.float32)
        self.metadata = []
        self.save()
        return {
            "status": "empty",
            "documents": 0,
            "chunks": 0,
            "dimensions": 0,
            "model": self.model_name,
        }

    def update_incremental(
        self,
        records: list[dict],
        batch_size: int = 32,
        show_progress: bool = False,
    ) -> dict:
        """
        Incrementally update embeddings: reuse vectors for unchanged notes and
        encode only newly added or modified notes.
        """
        if not records:
            raise EmbeddingError("No note records were provided.")

        if not self.load() or self.embeddings is None or not self.metadata:
            result = self.build(
                records,
                batch_size=batch_size,
                show_progress=show_progress,
            )
            result["status"] = "built"
            result["reused_notes"] = 0
            result["encoded_notes"] = len(records)
            return result

        # Group existing chunk indices by note relative_path.
        existing_by_path: dict[str, list[int]] = defaultdict(list)
        for idx, meta in enumerate(self.metadata):
            path = str(meta.get("relative_path", ""))
            if path:
                existing_by_path[path].append(idx)

        reused_indices: list[int] = []
        reused_metadata: list[dict[str, Any]] = []
        new_chunks: list[dict[str, Any]] = []
        reused_notes = 0
        encoded_notes = 0

        for record in records:
            path = str(record.get("relative_path", ""))
            content_hash = str(record.get("content_hash", ""))
            existing_idxs = existing_by_path.get(path, [])

            if (
                existing_idxs
                and content_hash
                and self.metadata[existing_idxs[0]].get("content_hash") == content_hash
            ):
                for idx in existing_idxs:
                    reused_indices.append(idx)
                    reused_metadata.append(self.metadata[idx])
                reused_notes += 1
            else:
                note_chunks = chunk_note_record(record)
                if note_chunks:
                    new_chunks.extend(note_chunks)
                    encoded_notes += 1

        if not new_chunks and len(reused_metadata) == len(self.metadata):
            return {
                "status": "reused",
                "documents": len(records),
                "chunks": len(self.metadata),
                "dimensions": int(self.embeddings.shape[1]),
                "model": self.model_name,
                "reused_notes": reused_notes,
                "encoded_notes": 0,
            }

        parts_embeddings: list[np.ndarray] = []
        parts_metadata: list[dict[str, Any]] = []

        if reused_indices:
            parts_embeddings.append(self.embeddings[reused_indices])
            parts_metadata.extend(reused_metadata)

        if new_chunks:
            new_vectors = self._encode_texts(
                [chunk["text"] for chunk in new_chunks],
                batch_size=batch_size,
                show_progress=show_progress,
            )
            parts_embeddings.append(new_vectors)
            parts_metadata.extend(new_chunks)

        if not parts_embeddings:
            raise EmbeddingError("All note contents are empty.")

        self.embeddings = (
            np.vstack(parts_embeddings)
            if len(parts_embeddings) > 1
            else parts_embeddings[0]
        )
        self.metadata = parts_metadata
        self.save()

        return {
            "status": "updated" if reused_notes > 0 else "built",
            "documents": len(records),
            "chunks": len(self.metadata),
            "dimensions": int(self.embeddings.shape[1]),
            "model": self.model_name,
            "reused_notes": reused_notes,
            "encoded_notes": encoded_notes,
        }

    def save(self):
        if self.embeddings is None:
            raise EmbeddingError("There are no embeddings to save.")

        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)

        index_temp = self.index_path.with_name(
            self.index_path.name + ".tmp.npz"
        )
        metadata_temp = self.metadata_path.with_name(
            self.metadata_path.name + ".tmp"
        )
        index_backup = self.index_path.with_name(self.index_path.name + ".bak")
        metadata_backup = self.metadata_path.with_name(self.metadata_path.name + ".bak")

        try:
            np.savez_compressed(
                index_temp,
                embeddings=self.embeddings,
            )

            with metadata_temp.open("w", encoding="utf-8") as file:
                json.dump(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "model_name": self.model_name,
                        "record_hash": self._record_hash_from_metadata(),
                        "records": self.metadata,
                    },
                    file,
                    ensure_ascii=False,
                    indent=2,
                )

            # The vectors and their metadata are one logical artifact. Keep
            # recoverable copies until both replacements have completed so a
            # filesystem error cannot leave a mixed old/new pair behind.
            if self.index_path.exists():
                shutil.copy2(self.index_path, index_backup)
            if self.metadata_path.exists():
                shutil.copy2(self.metadata_path, metadata_backup)

            index_temp.replace(self.index_path)
            metadata_temp.replace(self.metadata_path)
            self._load_attempted = True

        except Exception:
            for target, backup in (
                (self.index_path, index_backup),
                (self.metadata_path, metadata_backup),
            ):
                if backup.exists():
                    backup.replace(target)
            for path in (index_temp, metadata_temp):
                if path.exists():
                    path.unlink()
            raise
        finally:
            for path in (index_backup, metadata_backup):
                if path.exists():
                    path.unlink()

    def _record_hash_from_metadata(self) -> str:
        return self._record_hash(self.metadata)

    def load(self) -> bool:
        # Search requests reuse the in-memory vectors.  Reopening the NPZ and
        # JSON metadata on every query is expensive and provides no benefit;
        # EngineManager replaces this store after each successful reindex.
        if self._load_attempted:
            return self.embeddings is not None
        self._load_attempted = True

        if not self.index_path.is_file() or not self.metadata_path.is_file():
            return False

        try:
            with np.load(self.index_path, allow_pickle=False) as data:
                embeddings = data["embeddings"]

            with self.metadata_path.open(
                "r",
                encoding="utf-8",
            ) as file:
                metadata = json.load(file)

            if metadata.get("schema_version") != SCHEMA_VERSION:
                return False

            if metadata.get("model_name") != self.model_name:
                return False

            records = metadata.get("records", [])

            if len(records) != len(embeddings):
                return False

            self.embeddings = self._normalize(embeddings)
            self.metadata = records

            return True

        except Exception:
            self.embeddings = None
            self.metadata = []
            return False

    def is_current(self, records: list[dict]) -> bool:
        if not self.load():
            return False

        return (
            self._record_hash(self.metadata)
            == self._record_hash(records)
        )

    def ensure_index(
        self,
        records: list[dict],
        force_rebuild: bool = False,
    ) -> dict:
        if not force_rebuild and self.is_current(records):
            return {
                "status": "reused",
                "documents": len(records),
                "chunks": len(self.metadata),
                "model": self.model_name,
            }

        if not force_rebuild:
            return self.update_incremental(records)

        result = self.build(records)
        result["status"] = "built"
        return result

    def search_chunks(
        self,
        query: str,
        top_k: int = 30,
    ) -> list[dict]:
        if self.embeddings is None and not self.load():
            raise EmbeddingError(
                "Embedding index is unavailable. Build it first."
            )

        query = query.strip()
        if not query or len(self.metadata) == 0:
            return []

        model = self._load_model()

        try:
            query_vector = model.encode(
                [query],
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
        except Exception as error:
            raise EmbeddingError(
                f"Query embedding failed: {error}"
            ) from error

        query_vector = self._normalize(query_vector)[0]
        scores = self.embeddings @ query_vector

        count = min(max(0, top_k), len(scores))
        if count == 0:
            return []

        indices = np.argsort(scores)[::-1][:count]
        results = []

        for index in indices:
            result = dict(self.metadata[int(index)])
            result["score"] = float(scores[index])
            results.append(result)

        return results

    def search(
        self,
        query: str,
        top_k: int = 10,
    ) -> list[dict]:
        """Search chunks and aggregate back to deduplicated note-level results."""
        if self.embeddings is None and not self.load():
            raise EmbeddingError(
                "Embedding index is unavailable. Build it first."
            )

        query = query.strip()
        if not query or top_k <= 0 or len(self.metadata) == 0:
            return []

        chunk_results = self.search_chunks(
            query,
            top_k=max(top_k * 6, 60),
        )

        by_note: dict[str, list[dict]] = defaultdict(list)
        for chunk in chunk_results:
            path = str(chunk.get("relative_path", ""))
            if path:
                by_note[path].append(chunk)

        aggregated: list[dict] = []
        for path, note_chunks in by_note.items():
            note_chunks.sort(key=lambda item: item["score"], reverse=True)
            best = note_chunks[0]
            # Reward notes with multiple strong matching sections slightly,
            # while letting the top chunk remain the primary signal.
            top_scores = [max(0.0, item["score"]) for item in note_chunks[:2]]
            note_score = top_scores[0] + (
                0.08 * top_scores[1] if len(top_scores) > 1 else 0.0
            )

            aggregated.append({
                "id": best.get("id", ""),
                "title": best.get("title", ""),
                "relative_path": path,
                "content_hash": best.get("content_hash", ""),
                "score": float(min(1.0, note_score)),
                "semantic_score": float(max(0.0, best["score"])),
                "matched_chunks": [
                    {
                        "heading": c.get("heading", ""),
                        "chunk_index": c.get("chunk_index", 0),
                        "raw_text": c.get("raw_text", c.get("text", "")),
                        "score": float(c["score"]),
                    }
                    for c in note_chunks[:3]
                ],
            })

        aggregated.sort(key=lambda item: item["score"], reverse=True)
        return aggregated[:top_k]
