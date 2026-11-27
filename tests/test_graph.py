
import tempfile
import unittest
from pathlib import Path

import networkx as nx

from src.knowledge_graph.graph import (
    KnowledgeGraphBuilder,
    stable_id,
)


class TestKnowledgeGraph(unittest.TestCase):

    def setUp(self):
        self.records = [
            {
                "title": "Machine Learning",
                "relative_path": "Research/Machine Learning.md",
                "content_hash": "hash1",
                "file_size": 100,
                "metadata": {"word_count": 50},
                "tags": ["AI", "research"],
                "attachments": ["diagram.png"],
                "links": [
                    {
                        "target": "Neural Networks",
                        "alias": "NN",
                        "heading": None,
                        "embedded": False,
                        "link_type": "wikilink",
                    }
                ],
            },
            {
                "title": "Neural Networks",
                "relative_path": "Research/Neural Networks.md",
                "content_hash": "hash2",
                "file_size": 200,
                "metadata": {"word_count": 100},
                "tags": ["AI"],
                "attachments": [],
                "links": [],
            },
        ]

        self.builder = KnowledgeGraphBuilder()

    def test_stable_ids(self):
        first = stable_id("note", "Research/Example.md")
        second = stable_id("note", "Research/Example.md")

        self.assertEqual(first, second)

    def test_note_nodes(self):
        graph = self.builder.build(self.records).graph

        notes = [
            data
            for _, data in graph.nodes(data=True)
            if data.get("node_type") == "note"
        ]

        self.assertEqual(len(notes), 2)

    def test_folder_nodes(self):
        graph = self.builder.build(self.records).graph

        folders = [
            data
            for _, data in graph.nodes(data=True)
            if data.get("node_type") == "folder"
        ]

        self.assertEqual(len(folders), 1)

    def test_tag_relationships(self):
        graph = self.builder.build(self.records).graph

        relationships = [
            data.get("relationship")
            for _, _, data in graph.edges(data=True)
        ]

        self.assertIn("HAS_TAG", relationships)

    def test_note_link_resolution(self):
        graph = self.builder.build(self.records).graph

        relationships = [
            data.get("relationship")
            for _, _, data in graph.edges(data=True)
        ]

        self.assertIn("LINKS_TO", relationships)

    def test_attachment_relationships(self):
        graph = self.builder.build(self.records).graph

        relationships = [
            data.get("relationship")
            for _, _, data in graph.edges(data=True)
        ]

        self.assertIn("REFERENCES_ATTACHMENT", relationships)

    def test_graphml_export(self):
        graph = self.builder.build(self.records)

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "test.graphml"

            graph.export_graphml(output)

            self.assertTrue(output.exists())

            loaded = nx.read_graphml(output)

            self.assertEqual(
                loaded.number_of_nodes(),
                graph.graph.number_of_nodes(),
            )


if __name__ == "__main__":
    unittest.main()
