"""Tests for generated retrieval evaluation cases."""

import unittest

from src.knowledge_graph.evaluation import generate_synthetic_cases


class TestSyntheticEvaluationCases(unittest.TestCase):
    def test_generates_requested_count_with_expected_source(self):
        records = [
            {
                "title": "idea",
                "relative_path": "Office/3ds redesign/idea.md",
                "headings": ["Product journey"],
            },
            {
                "title": "Browser protocol",
                "relative_path": "Engineering/Browser protocol.md",
                "headings": [],
            },
        ]

        cases = generate_synthetic_cases(records, total_cases=100)

        self.assertEqual(len(cases), 100)
        self.assertTrue(all(len(case.expected_paths) == 1 for case in cases))
        self.assertTrue(any("3ds redesign" in case.query.casefold() for case in cases))


if __name__ == "__main__":
    unittest.main()
