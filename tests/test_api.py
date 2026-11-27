"""API integration tests for the FastAPI backend."""

import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import yaml
from fastapi.testclient import TestClient

from src.knowledge_graph.server import EngineManager, create_app


class FakeEmbeddingStore:
    """Keeps API tests deterministic and independent of model downloads."""

    def __init__(self, *args, **kwargs):
        self.model_name = "test-embedding-model"
        self.metadata = []

    def ensure_index(self, records, force_rebuild=False):
        self.metadata = list(records)
        return {
            "status": "built",
            "documents": len(records),
            "chunks": len(records),
            "model": self.model_name,
        }

    def load(self):
        return True


class TestServerAPI(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.vault_dir = self.root / "vault"
        self.data_dir = self.root / "data"
        self.config_path = self.root / "settings.yaml"

        self.vault_dir.mkdir()
        (self.vault_dir / "Office").mkdir()

        (self.vault_dir / "Office" / "playwright issue.md").write_text(
            "---\ntags: [playwright, scraper]\n---\n# Playwright Issue\n\n"
            "Installing playwright and Chromium are separate steps. "
            "The download timed out, so scraper.py uses Chrome directly.\n\n"
            "See also [[Scraper Architecture]].\n",
            encoding="utf-8",
        )
        (self.vault_dir / "Office" / "Scraper Architecture.md").write_text(
            "# Scraper Architecture\n\nUses Chrome DevTools Protocol.\n",
            encoding="utf-8",
        )

        self.config_path.write_text(
            yaml.safe_dump({
                "vault": {"path": str(self.vault_dir)},
                "assistant": {
                    "provider": "ollama",
                    "model": "qwen3:4b",
                    "ollama_url": "http://localhost:11434",
                },
                "storage": {"directory": str(self.data_dir)},
            }),
            encoding="utf-8",
        )

        self.app = create_app(config_path=self.config_path)
        self.client = TestClient(self.app)

    def tearDown(self):
        self.tmp.cleanup()

    def test_index_search_notes_graph_and_ask(self):
        # 1. Run indexing via API (mocking SentenceTransformer encoding speed with real store or checking full flow)
        with patch("src.knowledge_graph.server.EmbeddingStore", FakeEmbeddingStore):
            index_resp = self.client.post("/api/index/run", json={})
        self.assertEqual(index_resp.status_code, 200, index_resp.text)
        index_data = index_resp.json()
        self.assertEqual(index_data["ingestion"]["total_notes"], 2)
        self.assertGreaterEqual(index_data["graph"]["edges"], 1)

        # 2. Health endpoint
        health = self.client.get("/api/health").json()
        self.assertTrue(health["indexed"])
        self.assertEqual(health["notes"], 2)

        # 3. Search endpoint
        search = self.client.get(
            "/api/search",
            params={"q": "playwright issue", "mode": "keyword"},
        )
        self.assertEqual(search.status_code, 200)
        results = search.json()["results"]
        self.assertTrue(results)
        self.assertEqual(results[0]["title"], "Playwright Issue")

        # 4. Notes list & detail with backlinks
        notes_list = self.client.get("/api/notes").json()
        self.assertEqual(notes_list["total"], 2)

        detail = self.client.get("/api/notes/Office/Scraper Architecture.md")
        self.assertEqual(detail.status_code, 200)
        backlinks = detail.json()["connections"]["backlinks"]
        self.assertEqual(len(backlinks), 1)
        self.assertEqual(backlinks[0]["title"], "Playwright Issue")

        # 5. Graph endpoint
        graph = self.client.get("/api/graph").json()
        self.assertGreaterEqual(len(graph["nodes"]), 2)
        self.assertGreaterEqual(len(graph["edges"]), 1)

        # 6. Ask endpoint (mock Ollama)
        with patch("src.knowledge_graph.assistant.requests.post") as mock_post:
            mock_resp = Mock()
            mock_resp.raise_for_status.return_value = None
            mock_resp.json.return_value = {
                "message": {
                    "content": (
                        "The Playwright Chromium download timed out, so scraper.py "
                        "was configured to use Chrome directly [1]."
                    )
                }
            }
            mock_post.return_value = mock_resp

            ask = self.client.post(
                "/api/ask",
                json={"query": "tell me about the playwright issue", "use_semantic": False},
            )
            self.assertEqual(ask.status_code, 200, ask.text)
            self.assertIn("Playwright", ask.json()["answer"])
            self.assertEqual(ask.json()["sources"][0]["title"], "Playwright Issue")

        # 7. Config update & retrieval evaluation endpoints
        cfg_resp = self.client.put(
            "/api/config",
            json={"temperature": 0.15, "max_files": 6},
        )
        self.assertEqual(cfg_resp.status_code, 200)
        self.assertEqual(cfg_resp.json()["assistant"]["temperature"], 0.15)
        self.assertEqual(cfg_resp.json()["retrieval"]["max_files"], 6)

        eval_resp = self.client.post(
            "/api/evaluate",
            json={
                "cases": [
                    {
                        "query": "playwright issue",
                        "expected_paths": ["Office/playwright issue.md"],
                    }
                ],
                "use_semantic": False,
            },
        )
        self.assertEqual(eval_resp.status_code, 200)
        self.assertEqual(eval_resp.json()["passed_cases"], 1)
        self.assertEqual(eval_resp.json()["mrr"], 1.0)

    def test_empty_vault_indexes_successfully(self):
        for child in self.vault_dir.iterdir():
            if child.is_dir():
                for note in child.iterdir():
                    note.unlink()
                child.rmdir()

        response = self.client.post("/api/index/run", json={})

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["ingestion"]["total_notes"], 0)
        self.assertEqual(response.json()["embeddings"]["status"], "empty")

    def test_watcher_queues_an_index_after_a_note_changes(self):
        manager = EngineManager(self.config_path)
        manager.config.vault.watch_interval_seconds = 0.05
        manager.config.vault.watch_debounce_seconds = 0.05
        manager.start_indexing = Mock()
        manager.start_watcher()
        try:
            time.sleep(0.1)  # establish the initial vault snapshot
            (self.vault_dir / "new note.md").write_text("# New note", encoding="utf-8")
            time.sleep(0.2)
            manager.start_indexing.assert_called_once_with(trigger="watcher")
        finally:
            manager.stop_watcher()


if __name__ == "__main__":
    unittest.main()
