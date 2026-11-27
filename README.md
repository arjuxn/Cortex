# Cortex

Cortex is a local knowledge workspace for Markdown and Obsidian vaults. It indexes your notes, understands their links and structure, and lets you search, browse, connect, and ask questions with evidence-backed answers.

Your vault stays on your machine. Cortex stores its generated index locally and uses your local Ollama model for answers by default.

## What Cortex is for

Use Cortex when a folder of notes has become hard to navigate or remember. It helps you:

- ask natural-language questions and inspect the passages used in an answer;
- search by meaning, exact words, titles, headings, tags, and folder path;
- browse a tidy note library without opening a note until you choose it;
- follow wikilinks, backlinks, tags, folders, and unresolved references;
- map meaningful note-to-note connections, identify hub notes, unlinked notes, and links that need repair; and
- keep the index current while Cortex is running as your Markdown vault changes.

## Architecture

- **Ingestion & Parsing (`src/knowledge_graph/vault.py`, `parser.py`, `ingestion.py`)**: Reads Markdown files, YAML frontmatter, aliases, tags, wikilinks, Markdown links, headings, and attachments with SHA-256 incremental change detection.
- **Typed Knowledge Graph (`src/knowledge_graph/graph.py`)**: Builds a deterministic NetworkX `MultiDiGraph` with `note`, `folder`, `tag`, `attachment`, and `unresolved_reference` nodes and GraphML export.
- **Chunked Semantic Index (`src/knowledge_graph/embeddings.py`)**: Section-aware Markdown chunking (preserving heading breadcrumbs and fenced code blocks) with incremental embedding updates using `sentence-transformers/all-MiniLM-L6-v2`.
- **Hybrid Retrieval & Evidence Selection (`src/knowledge_graph/retrieval.py`, `evidence.py`, `assistant.py`)**: Combines calibrated semantic similarity, stopword-filtered BM25 with title/heading/tag boosts, and high-confidence anchor graph expansion (`LINKS_TO` + specific `HAS_TAG`), followed by section-coherent evidence extraction and grounded citation validation.
- **Evaluation (`src/knowledge_graph/evaluation.py`)**: Computes Recall@K, Precision@K, MRR, NDCG, latency, and evidence purity.
- **Backend (`src/knowledge_graph/server.py`, `run.py`)**: FastAPI server with SSE streaming Q&A, search, graph exploration, note inspection, incremental indexing, and static SPA serving.
- **Frontend (`frontend/`)**: Cortex's calm, keyboard-friendly React + TypeScript workspace with cited AI answers, note library, connection explorer, command palette, and indexing controls.

## Quick Start

### 1. Install Python dependencies

```powershell
pip install -r requirements.txt
```

### 2. Install a local model

Install [Ollama](https://ollama.com), then download the default model:

```powershell
ollama pull qwen3:4b
```

### 3. Build the frontend

```powershell
cd frontend
npm install
npm run build
cd ..
```

### 4. Configure and run

Set a vault path in `config/settings.local.yaml`, set `PKG_VAULT_PATH`, or choose it in Cortex’s **Settings** screen. The local settings file is ignored by Git, so a personal vault path is never committed. `config/settings.yaml` contains shareable defaults.

```powershell
python run.py
```

Open `http://127.0.0.1:8000` in your browser.

## First use

1. Open **Settings** and select your Markdown or Obsidian vault.
2. Build the index. Cortex reads Markdown, frontmatter, tags, headings, links, aliases, and attachments.
3. Use **Library** to search and read notes, or **Ask Cortex** to ask a question.
4. Open an evidence citation to see the exact source passages behind an answer.
5. Use **Connections** to explore direct note links. The view calls out high-connectivity notes, unlinked notes, and missing note targets rather than showing graph decoration alone.

### What “unresolved” means

An unresolved reference is a link in one of your notes whose target could not be found in the indexed vault. It usually means the target note was renamed, deleted, excluded from indexing, or linked with a different path. Cortex shows the note that contains the broken link so you can repair it.

### Automatic indexing

After the first successful index, the server watches Markdown file timestamps and sizes in the configured vault. Added, changed, renamed, and removed notes are re-indexed after a short debounce and become queryable without pressing **Run Indexing**. You can disable this in Settings; a stopped server cannot observe vault changes.

For frontend hot-reload during development, run `python run.py` alongside:

```powershell
cd frontend
npm run dev
```

## Configuration

The main options live in `config/settings.local.yaml` and can also be changed through Settings:

- `vault.path`: absolute path to the vault to index;
- `vault.watch_changes`: whether Cortex automatically notices note changes while the server is running;
- `vault.excluded_directories`: folders to skip;
- `assistant.model`: the Ollama model to use; and
- `retrieval.max_files` / `retrieval.max_context_chars`: how much source material is considered per answer.

Environment variables override local configuration: `PKG_VAULT_PATH`, `PKG_LLM_MODEL`, `PKG_OLLAMA_URL`, and `PKG_STORAGE_DIRECTORY`.

## Running Tests

```powershell
python -m unittest discover -s tests -v
```

Build-check the frontend with:

```powershell
cd frontend
npm run build
```
