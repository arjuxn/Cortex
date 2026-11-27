
"""Regression tests for query relevance and title matching."""

import json
import tempfile
import unittest
from pathlib import Path

from src.knowledge_graph.retrieval import HybridRetriever


class TestRetrievalRelevance(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

        self.index_path = self.root / "parsed_notes.jsonl"
        self.graph_path = self.root / "knowledge_graph.graphml"

        records = [
            {
                "id": "note-1",
                "title": "playwright issue",
                "relative_path": "Office/Scraper/playwright issue.md",
                "body": (
                    "Playwright could not launch Chromium because "
                    "the browser executable was missing. "
                    "The recommended resolution was to install "
                    "Chromium using playwright install chromium."
                ),
                "tags": ["playwright", "scraper"],
                "headings": ["Browser installation"],
            },
            {
                "id": "note-2",
                "title": "CODING REAL PROJECTS",
                "relative_path": "Web development/CODING REAL PROJECTS.md",
                "body": (
                    "Software decomposition is the process of "
                    "breaking a large project into smaller files. "
                    "Good software architecture requires careful "
                    "planning, modularity and separation of concerns. "
                ) * 20,
                "tags": ["programming", "software"],
                "headings": ["Software architecture"],
            },
            {
                "id": "note-3",
                "title": "Chrome devtools protocol",
                "relative_path": "Web development/Chrome devtools protocol.md",
                "body": (
                    "The Chrome DevTools Protocol provides a way "
                    "to control and inspect Chromium-based browsers."
                ),
                "tags": ["browser", "chromium"],
                "headings": ["Protocol overview"],
            },
            {
                "id": "note-4",
                "title": "About",
                "relative_path": "Portfolio/About.md",
                "body": "A short biography for a personal portfolio.",
                "tags": [],
                "headings": [],
            },
            {
                "id": "note-5",
                "title": "idea",
                "relative_path": "Office/3ds redesign/idea.md",
                "body": "A redesign proposal for the 3DS website.",
                "tags": [],
                "headings": [],
            },
        ]

        with self.index_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            for record in records:
                file.write(
                    json.dumps(record) + "\n"
                )

        self.retriever = HybridRetriever(
            index_path=self.index_path,
            graph_path=self.graph_path,
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_exact_title_match_ranks_first(self):
        results = self.retriever.search(
            "playwright issue",
            top_k=3,
            use_semantic=False,
            use_keyword=True,
            use_graph=False,
        )

        self.assertTrue(results)

        self.assertEqual(
            results[0]["title"],
            "playwright issue",
        )

    def test_specific_query_beats_generic_long_note(self):
        results = self.retriever.search(
            "tell me about the playwright issue i faced",
            top_k=3,
            use_semantic=False,
            use_keyword=True,
            use_graph=False,
        )

        self.assertTrue(results)

        self.assertEqual(
            results[0]["title"],
            "playwright issue",
        )

    def test_title_match_is_stronger_than_body_only_match(self):
        results = self.retriever.keyword_index.search(
            "playwright",
            top_k=3,
        )

        self.assertEqual(
            results[0]["title"],
            "playwright issue",
        )

    def test_exact_short_title_beats_incidental_semantic_match(self):
        results = self.retriever.search(
            "Chrome devtools protocol",
            top_k=3,
            use_semantic=False,
            use_keyword=True,
            use_graph=False,
        )

        self.assertEqual(results[0]["title"], "Chrome devtools protocol")

    def test_note_lookup_keeps_stop_word_titles(self):
        results = self.retriever.search(
            "Find the note about About.",
            top_k=3,
            use_semantic=False,
            use_keyword=True,
            use_graph=False,
        )

        self.assertEqual(results[0]["relative_path"], "Portfolio/About.md")

    def test_path_terms_disambiguate_a_generic_note_title(self):
        results = self.retriever.search(
            "summarize the 3DS website redesign",
            top_k=3,
            use_semantic=False,
            use_keyword=True,
            use_graph=False,
        )

        self.assertEqual(results[0]["relative_path"], "Office/3ds redesign/idea.md")

    def test_folder_filter_still_works(self):
        results = self.retriever.search(
            "playwright issue",
            top_k=5,
            folder="Office/Scraper",
            use_semantic=False,
            use_keyword=True,
            use_graph=False,
        )

        self.assertTrue(results)

        for result in results:
            self.assertTrue(
                result["relative_path"].startswith(
                    "Office/Scraper/"
                )
            )


if __name__ == "__main__":
    unittest.main()
