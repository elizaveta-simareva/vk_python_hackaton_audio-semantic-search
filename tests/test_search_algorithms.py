"""Офлайн-проверки поиска на коротких текстах и заданных вручную векторах."""

import unittest

import numpy as np

from core.models import Chunk, SearchResult
from search.bm25_search import BM25Search
from search.reranker import Reranker, fuse_rankings
from search.vector_search import VectorSearch


class BM25Tests(unittest.TestCase):
    def test_python_names_and_russian_spelling(self):
        index = BM25Search(["asyncio.to_thread", "счётчик", "for", "C++"])
        for query, expected in [
            ("to_thread", 0),
            ("Как работает asyncio.to_thread?", 0),
            ("СЧЕТЧИК", 1),
            ("for", 2),
            ("C++", 3),
        ]:
            with self.subTest(query=query):
                self.assertEqual(index.search(query, 1), [expected])

    def test_frequency_and_only_positive_matches(self):
        index = BM25Search(["цикл повтор", "список чисел", "Цикл, цикл!"])
        self.assertEqual(index.search("цикл", 10), [2, 0])
        self.assertEqual(index.search("цикл", 1), [2])

    def test_shorter_text_with_same_frequency_wins(self):
        index = BM25Search(["словарь хранит пары ключ значение", "словарь"])
        self.assertEqual(index.search("словарь", 2), [1, 0])

    def test_rare_word_has_more_weight(self):
        index = BM25Search(["код", "код", "генератор", "код"])
        self.assertEqual(index.search("код генератор", 1), [2])

    def test_no_matches(self):
        index = BM25Search(["список"])
        self.assertEqual(index.search("кортеж", 3), [])
        self.assertEqual(index.search("", 3), [])
        self.assertEqual(index.search("список", 0), [])
        self.assertEqual(BM25Search([]).search("список", 3), [])


class VectorSearchTests(unittest.TestCase):
    def test_direction_matters_more_than_length(self):
        # Косинусы равны примерно 0.71, -1, 1 и 0 соответственно.
        index = VectorSearch(np.array([[100, 100], [-1, 0], [1, 0], [0, 3]]))
        query = np.array([3, 0])
        self.assertEqual(index.search(query, 10), [2, 0, 3, 1])
        self.assertEqual(index.search(query, 2), [2, 0])

    def test_empty_matrix_and_zero_limit(self):
        query = np.array([1, 2])
        self.assertEqual(VectorSearch(np.empty((0, 2))).search(query, 3), [])
        self.assertEqual(VectorSearch(np.eye(2)).search(query, 0), [])

    def test_dimension_mismatch(self):
        with self.assertRaises(ValueError):
            VectorSearch(np.ones(3))
        with self.assertRaises(ValueError):
            VectorSearch(np.eye(2)).search(np.array([1, 2, 3]), 1)

    def test_zero_query_is_not_a_match(self):
        self.assertEqual(VectorSearch(np.eye(3)).search(np.zeros(3), 2), [])


class FusionTests(unittest.TestCase):
    def test_rrf_counts_positions_from_one(self):
        scores = fuse_rankings([7, 4, 9], [4, 2])
        self.assertEqual(set(scores), {7, 4, 9, 2})
        self.assertAlmostEqual(scores[7], 1 / 61)
        self.assertAlmostEqual(scores[4], 1 / 62 + 1 / 61)
        self.assertAlmostEqual(scores[9], 1 / 63)
        self.assertAlmostEqual(scores[2], 1 / 62)

    def test_duplicate_in_one_list_adds_no_extra_vote(self):
        self.assertEqual(fuse_rankings([5, 5], []), fuse_rankings([5]))
        self.assertEqual(fuse_rankings([], []), {})


class RerankerTests(unittest.TestCase):
    def test_exact_phrase_overtakes_separated_words(self):
        separated = Chunk("Цикл событий внутри программы", 0, 10)
        exact = Chunk("Запускаем цикл программы", 20, 30)
        candidates = [SearchResult(separated, 1.01), SearchResult(exact, 1.0)]
        results = Reranker().rerank("цикл программы", candidates)
        self.assertIsInstance(results, list)
        self.assertTrue(all(isinstance(r, SearchResult) for r in results))
        self.assertEqual([r.chunk for r in results], [exact, separated])
        self.assertGreater(results[0].score, 1.01)
        self.assertAlmostEqual(results[1].score, 1.01)

    def test_keep_best_quote_per_moment(self):
        weak = SearchResult(Chunk("пример кода", 0, 10), 0.4)
        best = SearchResult(Chunk("пример кода функции", 1, 11), 0.9)
        later = SearchResult(Chunk("другой пример", 30, 40), 0.6)
        results = Reranker().rerank("пример", [weak, later, best, best])
        self.assertEqual([r.chunk for r in results], [best.chunk, later.chunk])

    def test_no_candidates(self):
        self.assertEqual(Reranker().rerank("цикл", []), [])

    def test_same_phrase_at_different_times(self):
        first = SearchResult(Chunk("вызов", 0, 5), 1.0)
        later = SearchResult(Chunk("вызов", 30, 35), 1.0)
        results = Reranker().rerank("вызов", [later, first])
        self.assertEqual([r.chunk.start for r in results], [0, 30])


if __name__ == "__main__":
    unittest.main()
