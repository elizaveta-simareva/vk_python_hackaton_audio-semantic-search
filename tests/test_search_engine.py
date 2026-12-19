import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock

import numpy as np

from core.base import PipelineStep
from core.exceptions import PipelineError
from core.models import Chunk, Lecture, PipelineContext, SearchResult
from core.pipeline import Pipeline
from search import IndexBuilder, SearchEngine
from search.embedder import ModelUnavailable


class FakeEmbedder:
    """Слова «авто» и «машина» имеют одинаковый вектор."""

    def encode_documents(self, texts):
        return np.array([self.encode_query(text) for text in texts])

    def encode_query(self, text):
        if text in ("авто", "машина"):
            return np.array([1.0, 0.0])
        return np.array([0.0, 1.0])


class TestSearchEngine(unittest.TestCase):
    def setUp(self):
        self.embedder = Mock(spec=FakeEmbedder)
        self.engine = SearchEngine(embedder=self.embedder, semantic=False)
        self.quote = Chunk("  Кэш: быстрый доступ!  ", 12.25, 16.75)

    def test_pipeline_indexes_original_quote(self):
        context = PipelineContext(Lecture("a", "a.wav"), chunks=[self.quote])
        builder = IndexBuilder(self.engine)
        self.assertIsInstance(builder, PipelineStep)
        pipeline = Pipeline()
        pipeline.add_step(builder)
        self.assertIs(pipeline.run(context), context)

        results = self.engine.search("a", "кэш")
        self.assertIsInstance(results, list)
        self.assertEqual(len(results), 1)
        self.assertIsInstance(results[0], SearchResult)
        self.assertEqual(
            results[0].chunk, Chunk("  Кэш: быстрый доступ!  ", 12.25, 16.75)
        )
        self.embedder.encode_documents.assert_not_called()
        self.embedder.encode_query.assert_not_called()

    def test_missing_and_empty_indexes(self):
        with self.assertRaises(ValueError):
            self.engine.build_index(" ", [self.quote])
        with self.assertRaises(KeyError):
            self.engine.search("a", "кэш")
        self.engine.build_index("a", [Chunk(" \t", 0, 1), Chunk("", 1, 2)])
        self.assertEqual(self.engine.search("a", "кэш"), [])

    def test_failed_rebuild_keeps_previous_index(self):
        self.embedder.encode_documents.return_value = np.array([[1.0, 0.0]])
        self.embedder.encode_query.return_value = np.array([1.0, 0.0])
        engine = SearchEngine(embedder=self.embedder)
        engine.build_index("a", [self.quote])
        with self.assertRaises(ValueError):
            engine.build_index("a", [self.quote, Chunk("лишнее", 17, 18)])
        self.assertEqual(engine.search("a", "кэш")[0].chunk, self.quote)

    def test_requested_count_and_long_query(self):
        chunks = [Chunk(f"пример {i}", i, i + 1) for i in range(37)]
        self.engine.build_index("a", chunks)
        self.assertEqual(len(self.engine.search("a", "пример")), 3)
        for k in (1, 20, 21, 37):
            self.assertEqual(len(self.engine.search("a", "пример", k)), k)
        self.assertEqual(len(self.engine.search("a", "пример", 100)), 37)
        for k in (0, -1, True, 1.5):
            with self.subTest(k=k), self.assertRaises(ValueError):
                self.engine.search("a", "пример", k)
        long_query = "слово " * 700 + "пример 36"
        self.assertEqual(
            self.engine.search("a", long_query, 1)[0].chunk, chunks[-1]
        )
        for query in ("", " \n"):
            with self.subTest(length=len(query)), self.assertRaises(ValueError):
                self.engine.search("a", query)

    def test_independent_snapshots_and_reindexing(self):
        other = Chunk("Кэш процессора", 3, 5)
        self.engine.build_index("a", [self.quote])
        self.engine.build_index("b", [other])
        self.quote.text = "изменено"
        result = self.engine.search("a", "кэш")[0]
        result.chunk.start = 999
        self.assertEqual(
            self.engine.search("a", "кэш")[0].chunk,
            Chunk("  Кэш: быстрый доступ!  ", 12.25, 16.75),
        )

        new = Chunk("Память", 7, 9)
        self.engine.build_index("a", [new])
        self.assertEqual(self.engine.search("a", "кэш"), [])
        self.assertEqual(self.engine.search("a", "память")[0].chunk, new)
        self.assertEqual(
            [r.chunk for r in self.engine.search("b", "кэш")], [other]
        )

    def test_hybrid_search(self):
        engine = SearchEngine(embedder=FakeEmbedder())
        bike = Chunk("велосипед", 0, 1)
        car = Chunk("машина", 2, 3)
        engine.build_index("a", [bike, Chunk("  ", 1, 2), car])
        self.assertEqual(engine.search("a", "авто", 1)[0].chunk, car)
        self.assertEqual(len(engine.search("a", "авто")), 2)

        # Точное совпадение меняет порядок, предложенный моделью.
        service = Chunk("авто сервис", 4, 5)
        engine.build_index("b", [car, service])
        self.assertEqual(engine.search("b", "авто", 1)[0].chunk, service)

    def test_context_stops_at_long_pause(self):
        self.embedder.encode_documents.return_value = np.eye(3)
        self.embedder.encode_query.return_value = np.array([1, 0, 0.1])
        engine = SearchEngine(self.embedder)
        chunks = [Chunk("раз", 0, 1), Chunk("два", 6, 8), Chunk("три", 30, 32)]
        engine.build_index("a", chunks)
        hits = engine.search("a", "вопрос")
        self.assertEqual([hit.chunk for hit in hits], chunks)

    def test_cache_is_reset_on_rebuild(self):
        model = Mock(wraps=FakeEmbedder())
        engine = SearchEngine(model)
        engine.build_index("a", [self.quote])
        first = engine.search("a", "кэш")
        self.assertAlmostEqual(first[0].score, (1 / 11 + 0.5 / 11) * 1.1)
        self.assertEqual(engine.search("a", "кэш"), first)
        model.encode_query.assert_called_once_with("кэш")
        new = Chunk("Другой кэш", 20, 25)
        engine.build_index("a", [new])
        self.assertEqual(engine.search("a", "кэш")[0].chunk, new)
        self.assertEqual(model.encode_query.call_count, 2)

    def test_unavailable_model_keeps_bm25(self):
        self.embedder.encode_documents.side_effect = ModelUnavailable("offline")
        engine = SearchEngine(embedder=self.embedder)
        with self.assertLogs("search.search_engine", level="WARNING"):
            engine.build_index("a", [self.quote])
        self.assertEqual(engine.search("a", "кэш")[0].chunk, self.quote)
        self.assertEqual(engine.search("a", "велосипед"), [])
        self.embedder.encode_query.assert_not_called()

    def test_pipeline_reports_unexpected_error(self):
        error = RuntimeError("ошибка вычислений")
        self.embedder.encode_documents.side_effect = error
        pipeline = Pipeline()
        pipeline.add_step(IndexBuilder(SearchEngine(embedder=self.embedder)))
        context = PipelineContext(Lecture("a", "a.wav"), chunks=[self.quote])
        with (
            self.assertLogs("core.pipeline", level="ERROR"),
            self.assertRaises(PipelineError) as caught,
        ):
            pipeline.run(context)
        self.assertIs(caught.exception.__cause__, error)

    def test_read_during_reindex(self):
        started = Event()
        resume = Event()
        model = FakeEmbedder()
        engine = SearchEngine(embedder=model)
        engine.build_index("a", [self.quote])
        new = Chunk("Новый кэш", 20, 25)

        def delayed_encode(texts):
            started.set()
            self.assertTrue(resume.wait(timeout=5))
            return FakeEmbedder().encode_documents(texts)

        model.encode_documents = delayed_encode
        with ThreadPoolExecutor(max_workers=1) as pool:
            job = pool.submit(engine.build_index, "a", [new])
            try:
                self.assertTrue(started.wait(timeout=5))
                self.assertEqual(engine.search("a", "кэш")[0].chunk, self.quote)
            finally:
                resume.set()
            job.result()
        self.assertEqual(engine.search("a", "кэш")[0].chunk, new)
