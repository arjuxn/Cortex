
"""Tests for the local knowledge assistant."""

import unittest
from unittest.mock import patch, Mock

from src.knowledge_graph.assistant import (
    AssistantError,
    LocalAssistant,
)
from src.knowledge_graph.assistant import _is_broad_query, _is_critique_query


class FakeRetriever:

    def search(
        self,
        query,
        top_k=5,
        folder=None,
        use_semantic=True,
        use_keyword=True,
        use_graph=True,
    ):
        return [
            {
                "title": "Introduction to LLMs",
                "relative_path": "AI/Introduction to LLMs.md",
                "body": "LLMs are trained on large text datasets.",
                "score": 0.95,
            },
            {
                "title": "Transformer Architecture",
                "relative_path": "AI/Transformers.md",
                "body": "Transformers use attention mechanisms.",
                "score": 0.85,
            },
        ]


class EmptyRetriever:

    def search(self, *args, **kwargs):
        return []


class TestLocalAssistant(unittest.TestCase):

    def test_summary_is_not_misclassified_as_a_critique(self):
        self.assertFalse(_is_critique_query("Summarize my 3DS redesign idea"))
        self.assertFalse(_is_broad_query("Summarize my 3DS redesign idea"))
        self.assertTrue(_is_critique_query("Critique the quality of my notes"))

    def test_summary_uses_the_normal_grounded_prompt(self):
        assistant = LocalAssistant(retriever=FakeRetriever())
        messages = assistant._build_messages(
            query="Summarize my 3DS redesign idea",
            evidence=[
                {
                    "citation_id": 1,
                    "relative_path": "Office/3ds redesign/idea.md",
                    "title": "idea",
                    "text": "The site is an interactive product journey.",
                }
            ],
            broad=False,
            critique=False,
        )

        self.assertEqual(messages[0]["content"], assistant.SYSTEM_PROMPT)
        self.assertNotIn("structured critique", messages[-1]["content"].casefold())

    def setUp(self):
        self.assistant = LocalAssistant(
            retriever=FakeRetriever(),
            model="test-model",
        )

    def test_source_preparation(self):
        records = [
            {
                "title": "Test Note",
                "relative_path": "AI/Test.md",
                "body": "Example content.",
                "score": 0.9,
            }
        ]

        sources = self.assistant._prepare_sources(records)

        self.assertEqual(len(sources), 1)
        self.assertEqual(sources[0].title, "Test Note")
        self.assertEqual(sources[0].citation_id, 1)

    def test_context_contains_citations(self):
        records = [
            {
                "title": "Test Note",
                "relative_path": "AI/Test.md",
                "body": "Example content.",
                "score": 0.9,
            }
        ]

        sources = self.assistant._prepare_sources(records)
        context = self.assistant._format_context(sources)

        self.assertIn("[SOURCE 1]", context)
        self.assertIn("Example content.", context)

    def test_context_respects_size_limit(self):
        assistant = LocalAssistant(
            retriever=FakeRetriever(),
            max_context_chars=20,
            max_note_chars=100,
        )

        records = [
            {
                "title": "Large Note",
                "relative_path": "AI/Large.md",
                "body": "A" * 100,
            },
            {
                "title": "Second Note",
                "relative_path": "AI/Second.md",
                "body": "B" * 100,
            },
        ]

        sources = assistant._prepare_sources(records)

        total_chars = sum(
            len(source.content)
            for source in sources
        )

        self.assertLessEqual(total_chars, 20)

    def test_empty_question(self):
        with self.assertRaises(ValueError):
            self.assistant.ask("   ")

    def test_no_relevant_notes(self):
        assistant = LocalAssistant(
            retriever=EmptyRetriever()
        )

        result = assistant.ask("What is quantum computing?")

        self.assertEqual(result.sources, [])
        self.assertIn("couldn't find", result.answer)

    @patch("src.knowledge_graph.assistant.requests.post")
    def test_ollama_generation(self, mock_post):
        mock_response = Mock()

        mock_response.json.return_value = {
            "message": {
                "content": "LLMs are trained on large datasets [1]."
            }
        }

        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response

        messages = self.assistant._build_messages(
            "What are LLMs?",
            self.assistant._prepare_sources(
                FakeRetriever().search("What are LLMs?")
            ),
        )

        answer = self.assistant._generate(messages)

        self.assertIn("LLMs", answer)
        mock_post.assert_called_once()

    @patch("src.knowledge_graph.assistant.requests.post")
    def test_ollama_connection_error(self, mock_post):
        import requests

        mock_post.side_effect = requests.exceptions.ConnectionError()

        with self.assertRaises(AssistantError):
            self.assistant._generate([])

    def test_clean_answer_strips_orphan_closing_think_tag(self):
        raw = "Hmm, let me check source 1.\n</think>\n\nPlaywright could not find Chromium [1]."
        cleaned = self.assistant._clean_answer(raw)
        self.assertEqual(cleaned, "Playwright could not find Chromium [1].")

    @patch("src.knowledge_graph.assistant.requests.post")
    def test_streaming_hallucination_uses_grounded_fallback(self, mock_post):
        class StreamingResponse:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def raise_for_status(self):
                return None

            def iter_lines(self, decode_unicode=True):
                yield (
                    '{"message":{"content":"Kubernetes pods crashed due to an '
                    'expired TLS certificate."},"done":true}'
                )

        mock_post.return_value = StreamingResponse()
        events = list(self.assistant.ask_stream("What are LLMs?"))
        done = events[-1]["data"]["answer"]

        self.assertIn("couldn't generate a fully verified summary", done)


if __name__ == "__main__":
    unittest.main()
