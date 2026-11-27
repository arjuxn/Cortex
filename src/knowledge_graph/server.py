"""FastAPI backend for Cortex, a local knowledge workspace."""

from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse
from datetime import datetime, timezone
from contextlib import asynccontextmanager
import json
import threading
import time
import uuid

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse
import requests

from .assistant import AssistantError, LocalAssistant
from .config import AppConfig, load_config, save_config
from .embeddings import EmbeddingStore
from .evaluation import EvaluationCase, evaluate_retrieval
from .graph import KnowledgeGraphBuilder, get_note_connections, stable_id
from .ingestion import IngestionPipeline
from .retrieval import HybridRetriever
from .vault import Vault


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1)
    folder: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)
    history: list[dict[str, str]] = Field(default_factory=list)
    use_semantic: bool = True
    use_keyword: bool = True
    use_graph: bool = True
    model: str | None = None


class IndexRequest(BaseModel):
    vault_path: str | None = None
    force_rebuild_embeddings: bool = False
    background: bool = False


class ConfigUpdateRequest(BaseModel):
    vault_path: str | None = None
    watch_changes: bool | None = None
    excluded_directories: list[str] | None = None
    model: str | None = None
    ollama_url: str | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_files: int | None = Field(default=None, ge=1, le=30)
    max_context_chars: int | None = Field(default=None, ge=2000, le=60000)


class EvaluationCaseInput(BaseModel):
    query: str
    expected_paths: list[str]
    folder: str | None = None
    forbidden_paths: list[str] = Field(default_factory=list)


class EvaluationRequest(BaseModel):
    cases: list[EvaluationCaseInput]
    top_k: int = Field(default=5, ge=1, le=20)
    use_semantic: bool = True
    use_keyword: bool = True
    use_graph: bool = True


def _is_local_http_url(value: str) -> bool:
    """Allow the UI to configure only a loopback Ollama endpoint."""
    parsed = urlparse(value.strip())
    return (
        parsed.scheme in {"http", "https"}
        and parsed.hostname in {"localhost", "127.0.0.1", "::1"}
    )


class EngineManager:
    """Thread-safe container managing config, retriever, embeddings, and indexing."""

    def __init__(self, config_path: str | Path | None = None):
        self._lock = threading.RLock()
        self.config_path = config_path
        self.config: AppConfig = load_config(config_path)
        self._retriever: HybridRetriever | None = None
        self._embedding_store: EmbeddingStore | None = None
        self._jobs: dict[str, dict[str, Any]] = {}
        self._active_job_id: str | None = None
        self._watch_snapshot: dict[str, tuple[int, int]] | None = None
        self._watch_pending_at: float | None = None
        self._watcher_stop = threading.Event()
        self._watcher: threading.Thread | None = None

    @property
    def data_dir(self) -> Path:
        return self.config.storage_directory

    @property
    def index_path(self) -> Path:
        return self.data_dir / "parsed_notes.jsonl"

    @property
    def metadata_path(self) -> Path:
        return self.data_dir / "ingestion_metadata.json"

    @property
    def graph_path(self) -> Path:
        return self.data_dir / "knowledge_graph.graphml"

    @property
    def embedding_path(self) -> Path:
        return self.data_dir / "hybrid_embeddings.npz"

    @property
    def embedding_metadata_path(self) -> Path:
        return self.data_dir / "hybrid_embeddings_metadata.json"

    def reload_config(self) -> AppConfig:
        with self._lock:
            self.config = load_config(self.config_path)
            return self.config

    def resolve_vault_path(self) -> str:
        if self.config.vault.path:
            return self.config.vault.path
        if self.metadata_path.is_file():
            try:
                meta = json.loads(self.metadata_path.read_text(encoding="utf-8"))
                return str(meta.get("vault_path", ""))
            except Exception:
                pass
        return ""

    def get_embedding_store(self) -> EmbeddingStore:
        with self._lock:
            if self._embedding_store is None:
                self._embedding_store = EmbeddingStore(
                    index_path=self.embedding_path,
                    metadata_path=self.embedding_metadata_path,
                )
            return self._embedding_store

    def get_retriever(self) -> HybridRetriever:
        with self._lock:
            if not self.index_path.is_file():
                raise FileNotFoundError(
                    "Note index not found. Configure your vault path and run indexing first."
                )
            if self._retriever is None:
                self._retriever = HybridRetriever(
                    index_path=self.index_path,
                    graph_path=self.graph_path,
                    embedding_store=self.get_embedding_store(),
                )
            return self._retriever

    def invalidate(self) -> None:
        with self._lock:
            self._retriever = None
            self._embedding_store = None

    def _snapshot_vault(self) -> dict[str, tuple[int, int]] | None:
        """Return a cheap, stable signature for Markdown files in the vault."""
        vault_path = self.resolve_vault_path()
        if not vault_path:
            return None
        try:
            vault = Vault(vault_path, self.config.vault.excluded_directories)
            return {
                path.relative_to(vault.root).as_posix(): (
                    path.stat().st_mtime_ns,
                    path.stat().st_size,
                )
                for path in vault.list_markdown_files()
            }
        except (FileNotFoundError, NotADirectoryError, OSError, ValueError):
            return None

    def start_watcher(self) -> None:
        """Start one daemon watcher; it debounces changes into background jobs."""
        with self._lock:
            if self._watcher and self._watcher.is_alive():
                return
            self._watcher_stop.clear()
            self._watcher = threading.Thread(
                target=self._watch_loop,
                name="knowledge-graph-vault-watcher",
                daemon=True,
            )
            self._watcher.start()

    def stop_watcher(self) -> None:
        self._watcher_stop.set()

    def _watch_loop(self) -> None:
        while not self._watcher_stop.wait(self.config.vault.watch_interval_seconds):
            if not self.config.vault.watch_changes:
                self._watch_snapshot = None
                self._watch_pending_at = None
                continue
            snapshot = self._snapshot_vault()
            if snapshot is None:
                continue
            now = time.monotonic()
            if self._watch_snapshot is None:
                self._watch_snapshot = snapshot
                continue
            if snapshot != self._watch_snapshot:
                self._watch_snapshot = snapshot
                self._watch_pending_at = now
                continue
            if (
                self._watch_pending_at is not None
                and now - self._watch_pending_at >= self.config.vault.watch_debounce_seconds
            ):
                try:
                    self.start_indexing(trigger="watcher")
                except RuntimeError:
                    # A manual or earlier watcher job is still running.
                    pass
                self._watch_pending_at = None

    def start_indexing(
        self,
        vault_path_override: str | None = None,
        force_rebuild_embeddings: bool = False,
        trigger: str = "manual",
    ) -> dict[str, Any]:
        """Run indexing in a tracked background thread and return its job state."""
        with self._lock:
            if self._active_job_id:
                active = self._jobs.get(self._active_job_id, {})
                if active.get("status") in {"queued", "running"}:
                    raise RuntimeError("An indexing job is already running.")

            job_id = uuid.uuid4().hex
            job = {
                "id": job_id,
                "status": "queued",
                "trigger": trigger,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "started_at": None,
                "finished_at": None,
                "result": None,
                "error": None,
            }
            self._jobs[job_id] = job
            self._active_job_id = job_id

        def worker() -> None:
            with self._lock:
                job["status"] = "running"
                job["started_at"] = datetime.now(timezone.utc).isoformat()
            try:
                result = self.run_indexing(
                    vault_path_override=vault_path_override,
                    force_rebuild_embeddings=force_rebuild_embeddings,
                )
                with self._lock:
                    job["status"] = "completed"
                    job["result"] = result
            except Exception as error:
                with self._lock:
                    job["status"] = "failed"
                    job["error"] = str(error)
            finally:
                with self._lock:
                    job["finished_at"] = datetime.now(timezone.utc).isoformat()
                    if self._active_job_id == job_id:
                        self._active_job_id = None

        threading.Thread(target=worker, name=f"knowledge-graph-index-{job_id[:8]}", daemon=True).start()
        return dict(job)

    def get_index_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job else None

    def clear_local_index(self) -> dict[str, Any]:
        """Remove only generated artifacts; never modifies the source vault."""
        with self._lock:
            if self._active_job_id:
                raise RuntimeError("Cannot clear the index while indexing is running.")
            removed: list[str] = []
            for path in (
                self.index_path,
                self.metadata_path,
                self.graph_path,
                self.embedding_path,
                self.embedding_metadata_path,
                self.embedding_path.with_name(self.embedding_path.name + ".bak"),
                self.embedding_metadata_path.with_name(
                    self.embedding_metadata_path.name + ".bak"
                ),
            ):
                if path.is_file():
                    path.unlink()
                    removed.append(path.name)
            self.invalidate()
            return {"removed": removed}

    def make_assistant(self, model_override: str | None = None) -> LocalAssistant:
        retriever = self.get_retriever()
        return LocalAssistant(
            retriever=retriever,
            model=model_override or self.config.assistant.model,
            ollama_url=self.config.assistant.ollama_url,
            top_k=self.config.retrieval.max_files,
            timeout=self.config.assistant.request_timeout,
            max_context_chars=self.config.retrieval.max_context_chars,
            temperature=self.config.assistant.temperature,
        )

    def obsidian_url(self, relative_path: str) -> str | None:
        vault_path = self.resolve_vault_path()
        if not vault_path or not relative_path:
            return None
        vault_name = Path(vault_path).name
        encoded = quote(relative_path.replace("\\", "/"), safe="/")
        return f"obsidian://open?vault={quote(vault_name)}&file={encoded}"

    def check_ollama(self) -> dict[str, Any]:
        url = self.config.assistant.ollama_url.rstrip("/")
        try:
            resp = requests.get(f"{url}/api/tags", timeout=3)
            resp.raise_for_status()
            models = [
                m.get("name", "")
                for m in resp.json().get("models", [])
                if m.get("name")
            ]
            return {
                "reachable": True,
                "url": url,
                "configured_model": self.config.assistant.model,
                "models": models,
            }
        except Exception as error:
            return {
                "reachable": False,
                "url": url,
                "configured_model": self.config.assistant.model,
                "models": [],
                "error": str(error),
            }

    def run_indexing(
        self,
        vault_path_override: str | None = None,
        force_rebuild_embeddings: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            target_vault = (vault_path_override or self.resolve_vault_path()).strip()
            if not target_vault:
                raise ValueError(
                    "Vault path is not configured. Provide a valid Obsidian vault directory."
                )

            if vault_path_override and vault_path_override != self.config.vault.path:
                self.config = save_config(
                    {"vault": {"path": target_vault}},
                    self.config_path,
                )

            vault = Vault(
                root_path=target_vault,
                excluded_directories=self.config.vault.excluded_directories,
            )
            pipeline = IngestionPipeline(
                vault=vault,
                output_directory=self.data_dir,
            )
            ingestion_stats = pipeline.run()

            builder = KnowledgeGraphBuilder()
            records = builder.load_records(self.index_path)
            kg = builder.build(records)
            kg.export_graphml(self.graph_path)
            graph_stats = kg.statistics()

            self._embedding_store = EmbeddingStore(
                index_path=self.embedding_path,
                metadata_path=self.embedding_metadata_path,
            )
            embedding_stats = (
                self._embedding_store.ensure_index(
                    records,
                    force_rebuild=force_rebuild_embeddings,
                )
                if records
                else self._embedding_store.save_empty_index()
            )

            self._retriever = HybridRetriever(
                index_path=self.index_path,
                graph_path=self.graph_path,
                embedding_store=self._embedding_store,
            )
            self._watch_snapshot = self._snapshot_vault()
            self._watch_pending_at = None

            return {
                "ingestion": ingestion_stats,
                "graph": graph_stats,
                "embeddings": embedding_stats,
            }


def create_app(
    config_path: str | Path | None = None,
    frontend_dist_dir: str | Path | None = None,
) -> FastAPI:
    engine = EngineManager(config_path=config_path)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        engine.start_watcher()
        try:
            yield
        finally:
            engine.stop_watcher()

    app = FastAPI(
        title="Cortex",
        version="2.0.0",
        description="Local-first Markdown knowledge graph, hybrid retrieval, and AI workspace API.",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.engine = engine

    @app.get("/api/health")
    def health():
        indexed = engine.index_path.is_file()
        note_count = 0
        graph_nodes = 0
        graph_edges = 0
        embedding_chunks = 0

        if indexed:
            try:
                retriever = engine.get_retriever()
                note_count = len(retriever.records)
                graph_nodes = retriever.graph.number_of_nodes()
                graph_edges = retriever.graph.number_of_edges()
            except Exception:
                pass

        store = engine.get_embedding_store()
        if store.load():
            embedding_chunks = len(store.metadata)

        ingestion_meta = {}
        if engine.metadata_path.is_file():
            try:
                ingestion_meta = json.loads(
                    engine.metadata_path.read_text(encoding="utf-8")
                )
            except Exception:
                ingestion_meta = {}

        return {
            "status": "ok",
            "indexed": indexed,
            "vault_path": engine.resolve_vault_path(),
            "notes": note_count,
            "graph_nodes": graph_nodes,
            "graph_edges": graph_edges,
            "embedding_chunks": embedding_chunks,
            "embedding_model": store.model_name,
            "last_indexed_at": ingestion_meta.get("generated_at"),
            "ollama": engine.check_ollama(),
        }

    @app.get("/api/config")
    def get_config():
        cfg = engine.config
        return {
            "vault": {
                "path": engine.resolve_vault_path(),
                "excluded_directories": cfg.vault.excluded_directories,
                "watch_changes": cfg.vault.watch_changes,
                "watch_interval_seconds": cfg.vault.watch_interval_seconds,
                "watch_debounce_seconds": cfg.vault.watch_debounce_seconds,
            },
            "assistant": {
                "provider": cfg.assistant.provider,
                "model": cfg.assistant.model,
                "ollama_url": cfg.assistant.ollama_url,
                "temperature": cfg.assistant.temperature,
                "request_timeout": cfg.assistant.request_timeout,
            },
            "retrieval": {
                "max_files": cfg.retrieval.max_files,
                "max_context_chars": cfg.retrieval.max_context_chars,
            },
            "storage": {
                "directory": str(cfg.storage_directory),
            },
        }

    @app.put("/api/config")
    def update_config(payload: ConfigUpdateRequest):
        updates: dict[str, Any] = {}
        if (
            payload.vault_path is not None
            or payload.excluded_directories is not None
            or payload.watch_changes is not None
        ):
            vault_u: dict[str, Any] = {}
            if payload.vault_path is not None:
                vault_u["path"] = payload.vault_path.strip()
            if payload.excluded_directories is not None:
                vault_u["excluded_directories"] = payload.excluded_directories
            if payload.watch_changes is not None:
                vault_u["watch_changes"] = payload.watch_changes
            updates["vault"] = vault_u

        assistant_u: dict[str, Any] = {}
        if payload.model is not None:
            assistant_u["model"] = payload.model.strip()
        if payload.ollama_url is not None:
            ollama_url = payload.ollama_url.strip()
            if not _is_local_http_url(ollama_url):
                raise HTTPException(
                    status_code=400,
                    detail="Ollama URL must use a loopback http(s) endpoint.",
                )
            assistant_u["ollama_url"] = ollama_url
        if payload.temperature is not None:
            assistant_u["temperature"] = payload.temperature
        if assistant_u:
            updates["assistant"] = assistant_u

        retrieval_u: dict[str, Any] = {}
        if payload.max_files is not None:
            retrieval_u["max_files"] = payload.max_files
        if payload.max_context_chars is not None:
            retrieval_u["max_context_chars"] = payload.max_context_chars
        if retrieval_u:
            updates["retrieval"] = retrieval_u

        if updates:
            engine.config = save_config(updates, engine.config_path)

        return get_config()

    @app.post("/api/index/run")
    def run_index(payload: IndexRequest):
        try:
            if payload.background:
                return {
                    "job": engine.start_indexing(
                        vault_path_override=payload.vault_path,
                        force_rebuild_embeddings=payload.force_rebuild_embeddings,
                    )
                }
            return engine.run_indexing(
                vault_path_override=payload.vault_path,
                force_rebuild_embeddings=payload.force_rebuild_embeddings,
            )
        except (ValueError, FileNotFoundError, NotADirectoryError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        except Exception as error:
            raise HTTPException(status_code=500, detail=str(error)) from error

    @app.get("/api/index/jobs/{job_id}")
    def get_index_job(job_id: str):
        job = engine.get_index_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Index job not found")
        return job

    @app.delete("/api/index")
    def clear_index():
        try:
            return engine.clear_local_index()
        except RuntimeError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error

    @app.post("/api/ask")
    def ask_question(payload: AskRequest):
        try:
            assistant = engine.make_assistant(model_override=payload.model)
            response = assistant.ask(
                query=payload.query,
                top_k=payload.top_k,
                folder=payload.folder or None,
                history=payload.history,
                use_semantic=payload.use_semantic,
                use_keyword=payload.use_keyword,
                use_graph=payload.use_graph,
            )
            data = response.to_dict()
            for source in data.get("sources", []):
                source["obsidian_url"] = engine.obsidian_url(
                    source.get("relative_path", "")
                )
            return data
        except FileNotFoundError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        except AssistantError as error:
            raise HTTPException(status_code=502, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

    @app.post("/api/ask/stream")
    async def ask_question_stream(payload: AskRequest):
        try:
            assistant = engine.make_assistant(model_override=payload.model)
        except FileNotFoundError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error

        def event_generator():
            for event in assistant.ask_stream(
                query=payload.query,
                top_k=payload.top_k,
                folder=payload.folder or None,
                history=payload.history,
                use_semantic=payload.use_semantic,
                use_keyword=payload.use_keyword,
                use_graph=payload.use_graph,
            ):
                if event["event"] == "sources":
                    for src in event["data"].get("sources", []):
                        src["obsidian_url"] = engine.obsidian_url(
                            src.get("relative_path", "")
                        )
                yield {
                    "event": event["event"],
                    "data": json.dumps(event["data"], ensure_ascii=False),
                }

        return EventSourceResponse(event_generator())

    @app.get("/api/search")
    def search_notes(
        q: str = Query(..., min_length=1),
        top_k: int = Query(10, ge=1, le=50),
        folder: str | None = None,
        tag: str | None = None,
        mode: str = Query("hybrid", pattern="^(hybrid|semantic|keyword|graph)$"),
        strict: bool = True,
    ):
        try:
            retriever = engine.get_retriever()
        except FileNotFoundError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error

        use_semantic = mode in ("hybrid", "semantic")
        use_keyword = mode in ("hybrid", "keyword")
        use_graph = mode in ("hybrid", "graph")

        results = retriever.search(
            query=q,
            top_k=top_k if not tag else top_k * 3,
            folder=folder or None,
            use_semantic=use_semantic,
            use_keyword=use_keyword,
            use_graph=use_graph,
            strict_relevance=strict,
        )

        if tag:
            norm_tag = tag.strip().lstrip("#").casefold()
            results = [
                r
                for r in results
                if any(str(t).lstrip("#").casefold() == norm_tag for t in r.get("tags", []))
            ][:top_k]

        formatted = []
        for item in results:
            body = str(item.get("body", item.get("content", "")) or "").strip()
            formatted.append({
                "id": item.get("id", ""),
                "title": item.get("title", ""),
                "relative_path": item.get("relative_path", ""),
                "score": round(float(item.get("score", 0.0)), 4),
                "semantic_score": round(float(item.get("semantic_score", 0.0)), 4),
                "keyword_score": round(float(item.get("keyword_score", 0.0)), 4),
                "graph_score": round(float(item.get("graph_score", 0.0)), 4),
                "title_match_score": round(float(item.get("title_match_score", 0.0)), 4),
                "tags": item.get("tags", []),
                "headings": item.get("headings", []),
                "matched_chunks": item.get("matched_chunks", []),
                "graph_reasons": item.get("graph_reasons", []),
                "excerpt": body[:420],
                "word_count": item.get("metadata", {}).get("word_count", 0),
                "modified_at": item.get("modified_at"),
                "obsidian_url": engine.obsidian_url(item.get("relative_path", "")),
            })

        return {
            "query": q,
            "mode": mode,
            "count": len(formatted),
            "results": formatted,
        }

    @app.get("/api/notes")
    def list_notes(
        folder: str | None = None,
        tag: str | None = None,
        q: str | None = None,
    ):
        try:
            retriever = engine.get_retriever()
        except FileNotFoundError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error

        folder_counts: dict[str, int] = {}
        tag_counts: dict[str, int] = {}
        notes = []

        norm_folder = (folder or "").strip().replace("\\", "/").strip("/").casefold()
        norm_tag = (tag or "").strip().lstrip("#").casefold()
        norm_q = (q or "").strip().casefold()

        for record in retriever.records:
            rel_path = str(record.get("relative_path", "")).replace("\\", "/")
            parts = rel_path.split("/")[:-1]
            for idx in range(len(parts)):
                f_path = "/".join(parts[: idx + 1])
                folder_counts[f_path] = folder_counts.get(f_path, 0) + 1

            rec_tags = [str(t) for t in record.get("tags", []) if str(t).strip()]
            for t in rec_tags:
                tag_counts[t] = tag_counts.get(t, 0) + 1

            if norm_folder and not (
                rel_path.casefold().startswith(norm_folder + "/")
                or rel_path.casefold() == norm_folder
            ):
                continue

            if norm_tag and not any(t.casefold() == norm_tag for t in rec_tags):
                continue

            title = str(record.get("title", rel_path))
            body = str(record.get("body", record.get("content", "")) or "")
            if norm_q and norm_q not in title.casefold() and norm_q not in rel_path.casefold() and norm_q not in body.casefold():
                continue

            notes.append({
                "id": record.get("id", ""),
                "title": title,
                "relative_path": rel_path,
                "tags": rec_tags,
                "headings": record.get("headings", []),
                "word_count": record.get("metadata", {}).get("word_count", 0),
                "link_count": record.get("metadata", {}).get("link_count", 0),
                "modified_at": record.get("modified_at"),
                "excerpt": body.strip()[:260],
                "obsidian_url": engine.obsidian_url(rel_path),
            })

        return {
            "total": len(notes),
            "folders": [
                {"path": path, "count": count}
                for path, count in sorted(folder_counts.items(), key=lambda x: x[0].casefold())
            ],
            "tags": [
                {"name": name, "count": count}
                for name, count in sorted(tag_counts.items(), key=lambda x: (-x[1], x[0].casefold()))
            ],
            "notes": notes,
        }

    @app.get("/api/notes/{relative_path:path}")
    def get_note(relative_path: str):
        try:
            retriever = engine.get_retriever()
        except FileNotFoundError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error

        normalized = relative_path.replace("\\", "/").lstrip("/")
        record = retriever.records_by_path.get(normalized)
        if record is None:
            for path, rec in retriever.records_by_path.items():
                if path.casefold() == normalized.casefold():
                    record = rec
                    normalized = path
                    break

        if record is None:
            raise HTTPException(status_code=404, detail=f"Note not found: {relative_path}")

        connections = get_note_connections(retriever.graph, normalized)
        return {
            "id": record.get("id", ""),
            "title": record.get("title", ""),
            "relative_path": normalized,
            "body": record.get("body", record.get("content", "")),
            "frontmatter": record.get("frontmatter", {}),
            "aliases": record.get("aliases", []),
            "tags": record.get("tags", []),
            "headings": record.get("headings", []),
            "metadata": record.get("metadata", {}),
            "modified_at": record.get("modified_at"),
            "obsidian_url": engine.obsidian_url(normalized),
            "connections": connections,
        }

    @app.get("/api/graph")
    def get_graph(
        center: str | None = None,
        depth: int = Query(1, ge=1, le=2),
        include_tags: bool = True,
        include_folders: bool = False,
        include_attachments: bool = False,
        include_unresolved: bool = False,
        connected_only: bool = True,
        q: str | None = None,
        limit: int = Query(320, ge=10, le=1000),
    ):
        try:
            retriever = engine.get_retriever()
        except FileNotFoundError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error

        graph = retriever.graph
        allowed_types = {"note"}
        if include_tags:
            allowed_types.add("tag")
        if include_folders:
            allowed_types.add("folder")
        if include_attachments:
            allowed_types.add("attachment")
        if include_unresolved:
            allowed_types.add("unresolved_reference")

        # Determine node subset
        selected_ids: set[str] = set()
        if center:
            center_id = stable_id("note", center)
            if center_id not in graph:
                for nid, data in graph.nodes(data=True):
                    if data.get("path", "").casefold() == center.casefold():
                        center_id = nid
                        break

            if center_id in graph:
                frontier = {center_id}
                visited = {center_id}
                for _ in range(depth):
                    next_frontier: set[str] = set()
                    for nid in frontier:
                        neighbors = set(graph.successors(nid)) | set(graph.predecessors(nid))
                        for nb in neighbors:
                            nb_type = graph.nodes[nb].get("node_type", "")
                            if nb_type in allowed_types and nb not in visited:
                                visited.add(nb)
                                next_frontier.add(nb)
                    frontier = next_frontier
                selected_ids = visited
        else:
            norm_q = (q or "").strip().casefold()

            def has_note_link(node_id: str) -> bool:
                return any(
                    edge.get("relationship") == "LINKS_TO"
                    for _, _, edge in graph.in_edges(node_id, data=True)
                ) or any(
                    edge.get("relationship") == "LINKS_TO"
                    for _, _, edge in graph.out_edges(node_id, data=True)
                )

            candidate_nodes = [
                (nid, graph.degree(nid), data)
                for nid, data in graph.nodes(data=True)
                if data.get("node_type") in allowed_types
                and (not connected_only or data.get("node_type") != "note" or has_note_link(nid))
                and (
                    not norm_q
                    or norm_q in str(data.get("title", "")).casefold()
                    or norm_q in str(data.get("name", "")).casefold()
                    or norm_q in str(data.get("path", "")).casefold()
                    or norm_q in str(data.get("target", "")).casefold()
                )
            ]
            # Prioritize note nodes and higher-degree hubs within the limit.
            candidate_nodes.sort(
                key=lambda item: (
                    0 if item[2].get("node_type") == "note" else 1,
                    -item[1],
                )
            )
            selected_ids = {nid for nid, _, _ in candidate_nodes[:limit]}

            # A missing target is only useful when the note that references it
            # is visible too. Keep that source note in the inspection view,
            # even when the normal graph is hiding unlinked notes.
            if include_unresolved:
                selected_ids.update(
                    src
                    for src, dst, edge in graph.edges(data=True)
                    if dst in selected_ids
                    and edge.get("relationship") == "REFERENCES_UNRESOLVED"
                    and graph.nodes[src].get("node_type") == "note"
                )

        nodes = []
        for nid in selected_ids:
            data = graph.nodes[nid]
            node_type = data.get("node_type", "unknown")
            label = (
                data.get("title")
                or data.get("name")
                or data.get("target")
                or data.get("path")
                or nid
            )
            nodes.append({
                "id": nid,
                "type": node_type,
                "label": str(label),
                "path": str(data.get("path", "")),
                "degree": int(graph.degree(nid)),
                "word_count": int(data.get("word_count", 0) or 0),
            })

        edges = []
        seen_edges: set[tuple[str, str, str]] = set()
        for src, dst, data in graph.edges(data=True):
            if src in selected_ids and dst in selected_ids:
                rel = str(data.get("relationship", "RELATED"))
                key = (src, dst, rel)
                if key not in seen_edges:
                    seen_edges.add(key)
                    edges.append({
                        "source": src,
                        "target": dst,
                        "relationship": rel,
                    })

        # Full-graph summary counts
        node_types: dict[str, int] = {}
        for _, data in graph.nodes(data=True):
            nt = str(data.get("node_type", "unknown"))
            node_types[nt] = node_types.get(nt, 0) + 1

        rel_types: dict[str, int] = {}
        for _, _, data in graph.edges(data=True):
            rt = str(data.get("relationship", "unknown"))
            rel_types[rt] = rel_types.get(rt, 0) + 1

        isolated_notes = sum(
            1
            for nid, data in graph.nodes(data=True)
            if data.get("node_type") == "note"
            and not any(
                edge.get("relationship") == "LINKS_TO"
                for _, _, edge in graph.in_edges(nid, data=True)
            )
            and not any(
                edge.get("relationship") == "LINKS_TO"
                for _, _, edge in graph.out_edges(nid, data=True)
            )
        )

        return {
            "nodes": nodes,
            "edges": edges,
            "stats": {
                "total_nodes": graph.number_of_nodes(),
                "total_edges": graph.number_of_edges(),
                "visible_nodes": len(nodes),
                "visible_edges": len(edges),
                "node_types": node_types,
                "relationships": rel_types,
                "isolated_notes": isolated_notes,
                "unresolved_references": node_types.get("unresolved_reference", 0),
                "note_links": rel_types.get("LINKS_TO", 0),
            },
        }

    @app.post("/api/evaluate")
    def run_evaluation(payload: EvaluationRequest):
        try:
            retriever = engine.get_retriever()
        except FileNotFoundError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error

        cases = [
            EvaluationCase(
                query=c.query,
                expected_paths=c.expected_paths,
                folder=c.folder,
                forbidden_paths=c.forbidden_paths,
            )
            for c in payload.cases
        ]
        return evaluate_retrieval(
            retriever=retriever,
            cases=cases,
            top_k=payload.top_k,
            use_semantic=payload.use_semantic,
            use_keyword=payload.use_keyword,
            use_graph=payload.use_graph,
        )

    dist_path = (
        Path(frontend_dist_dir)
        if frontend_dist_dir
        else Path(__file__).resolve().parents[2] / "frontend" / "dist"
    )

    if dist_path.is_dir():
        assets_dir = dist_path / "assets"
        if assets_dir.is_dir():
            app.mount(
                "/assets",
                StaticFiles(directory=str(assets_dir)),
                name="frontend-assets",
            )

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str):
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API route not found")
            candidate = dist_path / full_path
            if full_path and candidate.is_file():
                return FileResponse(candidate)
            index_file = dist_path / "index.html"
            if index_file.is_file():
                return FileResponse(index_file)
            raise HTTPException(status_code=404, detail="Frontend build not found")

    return app


app = create_app()
