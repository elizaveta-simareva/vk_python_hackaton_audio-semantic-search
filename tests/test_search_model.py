"""Проверки настоящей E5. Без локальных весов пропускаются, сеть не нужна."""

import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from search.embedder import Embedder, ModelUnavailable
from search.vector_search import VectorSearch


class TestModelLoading(unittest.TestCase):
    def test_empty_batch_needs_no_model(self):
        self.assertEqual(Embedder().encode_documents([]).shape, (0, 384))

    def test_offline_without_cached_weights(self):
        with (
            TemporaryDirectory() as folder,
            patch("huggingface_hub.hf_hub_download", side_effect=OSError),
            self.assertRaises(ModelUnavailable) as error,
        ):
            Embedder(folder).encode_query("поиск")
        self.assertIsInstance(error.exception.__cause__, OSError)


class TestModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Embedder()
        folder = cls.model.directory / "onnx"
        model = folder / "model_qint8_avx512_vnni.onnx"
        if not model.is_file() or not (folder / "tokenizer.json").is_file():
            raise unittest.SkipTest("Нет локальной модели E5")

    def test_cross_language_search(self):
        texts = [
            "The library closes at midnight and reopens in the morning.",
            "A for loop repeats a block of instructions for each item.",
            "Фотосинтез помогает растениям получать энергию солнечного света.",
        ]
        vectors = self.model.encode_documents(texts)
        self.assertEqual(vectors.shape, (3, 384))
        index = VectorSearch(vectors)
        for question, expected in [
            ("Как повторить действия для каждого элемента?", 1),
            ("How do plants get energy from sunlight?", 2),
        ]:
            query = self.model.encode_query(question)
            self.assertEqual(index.search(query, 1), [expected])

    def test_long_text_keeps_its_tail(self):
        common = "Обычное предложение. " * 300
        first = common + "морской корабль " * 100
        second = common + "футбольная команда " * 100
        vectors = self.model.encode_documents([first, second])
        self.assertTrue(np.isfinite(vectors).all())
        self.assertFalse(np.allclose(vectors[0], vectors[1]))
        self.assertFalse(
            np.allclose(
                self.model.encode_query(first), self.model.encode_query(second)
            )
        )
