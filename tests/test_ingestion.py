
import json
import tempfile
import unittest
from pathlib import Path

from src.knowledge_graph.parser import MarkdownParser
from src.knowledge_graph.vault import Vault
from src.knowledge_graph.ingestion import IngestionPipeline


class TestMarkdownParser(unittest.TestCase):

    def setUp(self):
        self.parser = MarkdownParser()

    def test_frontmatter(self):
        content = """---
title: Test Note
tags:
  - artificial-intelligence
  - research
---
# Main Heading

Some content.
"""

        note = self.parser.parse(content)

        self.assertEqual(note.title, "Test Note")
        self.assertIn("research", note.tags)
        self.assertEqual(note.headings, ["Main Heading"])

    def test_semantic_titles_take_precedence_over_filename(self):
        content = "---\ntitle: A Better Title\n---\n# Heading Title\n"
        note = self.parser.parse(content, title="filename title")

        self.assertEqual(note.title, "A Better Title")

    def test_wikilinks(self):
        content = """
This links to [[Machine Learning]].
This uses an alias [[Neural Networks|NN]].
"""

        note = self.parser.parse(content)

        targets = [link.target for link in note.links]

        self.assertIn("Machine Learning", targets)
        self.assertIn("Neural Networks", targets)

    def test_attachments(self):
        content = "Here is an image ![[diagram.png]]"

        note = self.parser.parse(content)

        self.assertIn("diagram.png", note.attachments)

    def test_code_blocks_are_ignored(self):
        content = """
# Real content

```markdown
[[Not A Real Link]]
#fake-tag
```

[[Real Link]]
"""

        note = self.parser.parse(content)

        targets = [link.target for link in note.links]

        self.assertIn("Real Link", targets)
        self.assertNotIn("Not A Real Link", targets)


class TestIngestion(unittest.TestCase):

    def test_ingestion_pipeline(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "vault"
            output = Path(temporary) / "output"

            root.mkdir()

            (root / "First Note.md").write_text(
                "---\ntags: [test]\n---\n# First Note\nHello",
                encoding="utf-8",
            )

            (root / "Second Note.md").write_text(
                "# Second Note\n[[First Note]]",
                encoding="utf-8",
            )

            vault = Vault(root)

            pipeline = IngestionPipeline(
                vault=vault,
                output_directory=output,
            )

            result = pipeline.run()

            self.assertEqual(result["total_notes"], 2)
            self.assertEqual(result["added"], 2)

            index = output / "parsed_notes.jsonl"

            self.assertTrue(index.exists())

            records = [
                json.loads(line)
                for line in index.read_text(
                    encoding="utf-8"
                ).splitlines()
            ]

            self.assertEqual(len(records), 2)

            # Running again should detect unchanged notes.
            second_result = pipeline.run()

            self.assertEqual(second_result["unchanged"], 2)
            self.assertEqual(second_result["added"], 0)


if __name__ == "__main__":
    unittest.main()
