"""Regression tests for coherent evidence selection and answer validation."""

import unittest

from src.knowledge_graph.evidence import EvidencePassage, EvidenceSelector


class TestEvidenceSelector(unittest.TestCase):
    def setUp(self):
        self.selector = EvidenceSelector()

    def test_unrelated_source_is_filtered_out(self):
        sources = [
            {
                "citation_id": 1,
                "title": "playwright issue",
                "relative_path": "Office/Scraper/playwright issue.md",
                "score": 0.92,
                "semantic_score": 0.85,
                "body": (
                    "Because installing the Python Playwright package and installing "
                    "a browser for Playwright are two separate operations.\n\n"
                    "```powershell\npip install playwright\n```\n\n"
                    "Playwright complained that the executable did not exist in ms-playwright.\n\n"
                    "Once we change scraper.py to explicitly use Chrome, the issue goes away."
                ),
            },
            {
                "citation_id": 2,
                "title": "How to Write the Perfect Function",
                "relative_path": "Web development/How to Write the Perfect Function.md",
                "score": 0.12,
                "semantic_score": 0.10,
                "body": (
                    "A good function is a boundary for managing complexity.\n\n"
                    "Humans have limited working memory and cannot reason about millions of lines."
                ),
            },
        ]

        passages = self.selector.select(
            "hey in brief tell me about the playwright issue i faced",
            sources,
        )

        self.assertTrue(passages)
        titles = {p.title for p in passages}
        self.assertEqual(titles, {"playwright issue"})
        joined = "\n".join(p.text for p in passages)
        self.assertIn("two separate operations", joined)
        self.assertIn("scraper.py", joined)

    def test_paraphrased_answer_passes_validation(self):
        evidence = [
            EvidencePassage(
                citation_id=1,
                title="playwright issue",
                relative_path="Office/Scraper/playwright issue.md",
                text=(
                    "Installing the Python Playwright package and installing a browser "
                    "are separate operations. The Chromium download timed out, so "
                    "scraper.py was updated to use the existing Chrome executable."
                ),
                relevance_score=0.9,
            )
        ]

        answer = (
            "You encountered a Playwright browser error because installing the Python "
            "package does not download Chromium automatically [1]. The Chromium download "
            "timed out, so you configured scraper.py to launch your locally installed "
            "Chrome browser instead [1]."
        )

        supported, unsupported = self.selector.validate_answer(answer, evidence)
        self.assertTrue(supported, f"Unexpectedly unsupported: {unsupported}")

    def test_hallucinated_answer_fails_validation(self):
        evidence = [
            EvidencePassage(
                citation_id=1,
                title="playwright issue",
                relative_path="Office/Scraper/playwright issue.md",
                text="Playwright could not find Chromium because the download timed out.",
                relevance_score=0.9,
            )
        ]

        answer = (
            "Kubernetes pods crashed due to an expired TLS certificate on the "
            "PostgreSQL cluster in us-east-1 during Thursday maintenance."
        )

        supported, unsupported = self.selector.validate_answer(answer, evidence)
        self.assertFalse(supported)
        self.assertTrue(unsupported)


if __name__ == "__main__":
    unittest.main()
