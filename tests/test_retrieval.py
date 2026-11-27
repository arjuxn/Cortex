
import json
import tempfile
import unittest
from pathlib import Path

from src.knowledge_graph.retrieval import (
    BM25Index,
    HybridRetriever,
    tokenize,
)


class TestBM25(unittest.TestCase):

    def setUp(self):
        self.records = [
            {
                "title": "Neural Networks",
                "relative_path": "AI/Neural Networks.md",
                "body": "Neural networks learn patterns using layers and weights.",
                "tags": ["AI", "deep-learning"],
                "headings": ["Training"],
            },
            {
                "title": "Database Systems",
                "relative_path": "CS/Databases.md",
                "body": "Relational databases store structured information.",
                "tags": ["database"],
                "headings": ["SQL"],
            },
        ]

        self.index = BM25Index(self.records)

    def test_tokenization(self):
        tokens = tokenize("LLM agents use Python and C++")

        self.assertIn("llm", tokens)
        self.assertIn("agents", tokens)
        self.assertIn("c++", tokens)

    def test_keyword_search(self):
        results = self.index.search("neural networks", top_k=2)

        self.assertTrue(results)
        self.assertEqual(
            results[0]["title"],
            "Neural Networks",
        )

    def test_empty_query(self):
        self.assertEqual(self.index.search(""), [])


class TestHybridRetriever(unittest.TestCase):

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

        self.index_path = self.root / "parsed_notes.jsonl"
        self.graph_path = self.root / "knowledge_graph.graphml"

        self.records = [
            {
                "id": "note-1",
                "title": "Neural Networks",
                "relative_path": "AI/Neural Networks.md",
                "body": "Neural networks learn patterns using layers and weights.",
                "content_hash": "hash1",
                "tags": ["AI"],
                "headings": ["Training"],
            },
            {
                "id": "note-2",
                "title": "Deep Learning",
                "relative_path": "AI/Deep Learning.md",
                "body": "Deep learning uses neural network architectures.",
                "content_hash": "hash2",
                "tags": ["AI"],
                "headings": ["Models"],
            },
            {
                "id": "note-3",
                "title": "Database Systems",
                "relative_path": "CS/Databases.md",
                "body": "Relational databases store structured information.",
                "content_hash": "hash3",
                "tags": ["database"],
                "headings": ["SQL"],
            },
        ]

        with self.index_path.open("w", encoding="utf-8") as file:
            for record in self.records:
                file.write(json.dumps(record) + "\n")

        self.retriever = HybridRetriever(
            index_path=self.index_path,
            graph_path=self.graph_path,
        )

    def tearDown(self):
        self.temporary.cleanup()

    def test_keyword_only_search(self):
        results = self.retriever.search(
            "neural networks",
            top_k=5,
            use_semantic=False,
            use_graph=False,
        )

        self.assertTrue(results)
        self.assertEqual(
            results[0]["title"],
            "Neural Networks",
        )

    def test_folder_filter(self):
        results = self.retriever.search(
            "information",
            top_k=5,
            folder="CS",
            use_semantic=False,
            use_graph=False,
        )

        self.assertTrue(results)

        for result in results:
            self.assertTrue(
                result["relative_path"].startswith("CS/")
            )

    def test_folder_topics(self):
        topics = self.retriever.get_folder_topics(
            folder="",
            top_k=5,
        )

        self.assertEqual(topics[0]["name"], "AI")
        self.assertEqual(topics[0]["note_count"], 2)

    def test_folder_topics_nested(self):
        topics = self.retriever.get_folder_topics(
            folder="AI",
            top_k=5,
        )

        self.assertEqual(topics, [])

    def test_empty_query(self):
        results = self.retriever.search(
            "",
            use_semantic=False,
            use_graph=False,
        )

        self.assertEqual(results, [])


if __name__ == "__main__":
    unittest.main()
