"""Tests for the Task 06 retrievers: one normal search and three edge cases.

Run from the RAGUnderPressure project root with the code copied beside scripts/:

    python -m unittest test_retrieval -v
"""

from __future__ import annotations

import unittest
from pathlib import Path

from retrieve import TOP_K, DenseRetriever, TfidfRetriever, is_blank, load_passages

PASSAGES = Path("generated/task06-passages.jsonl")


class RetrieverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.passage_ids, cls.passage_texts = load_passages(PASSAGES)
        cls.tfidf = TfidfRetriever(cls.passage_texts)
        cls.dense = DenseRetriever(cls.passage_texts)

    def text_of(self, passage_id: str) -> str:
        return self.passage_texts[self.passage_ids.index(passage_id)].lower()

    def test_normal_search_finds_mitochondria_for_paraphrase(self):
        """A paraphrase with no keyword overlap should still reach the mitochondrion pages."""
        query = "Which organelle is the powerhouse of the cell?"
        tfidf_hits = self.tfidf.search(query, self.passage_ids)
        dense_hits = self.dense.search(query, self.passage_ids)

        self.assertEqual(len(tfidf_hits), TOP_K)
        self.assertEqual(len(dense_hits), TOP_K)
        self.assertIn("mitochondri", self.text_of(dense_hits[0]))
        self.assertTrue(any("mitochondri" in self.text_of(pid) for pid in dense_hits[:3]))

    def test_empty_and_whitespace_query_returns_empty_list(self):
        for query in ("", "   ", "\n\t "):
            self.assertTrue(is_blank(query))
            self.assertEqual(self.tfidf.search(query, self.passage_ids), [])
            self.assertEqual(self.dense.search(query, self.passage_ids), [])

    def test_unfamiliar_term_differs_between_methods(self):
        """A made-up word: TF-IDF finds nothing, dense still returns k scored passages."""
        query = "cryptochlorophyllase"
        self.assertEqual(self.tfidf.search(query, self.passage_ids), [])
        self.assertEqual(len(self.dense.search(query, self.passage_ids)), TOP_K)

    def test_ranking_is_deterministic(self):
        query = "How do bryophytes differ from pteridophytes?"
        first = self.dense.search(query, self.passage_ids)
        second = self.dense.search(query, self.passage_ids)
        self.assertEqual(first, second)
        self.assertEqual(len(set(first)), len(first))


if __name__ == "__main__":
    unittest.main(verbosity=2)
