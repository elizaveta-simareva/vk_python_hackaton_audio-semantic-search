from unittest import TestCase

from core.models import Chunk, Segment
from transcription.chunker import TextChunker


class TestTextChunker(TestCase):

    def setUp(self):
        self.chunker = TextChunker()

    def test_clean_text(self):
        self.assertEqual(
            self.chunker.clean_text("  Привет   мир  "),
            "Привет мир"
        )
        self.assertEqual(
            self.chunker.clean_text("Python\nэто\tязык"),
            "Python это язык"
        )

    def test_split(self):
        segments = [
            Segment("Сегодня изучаем", 0.0, 10.0),
            Segment("Python", 10.0, 25.0),
            Segment("Рассмотрим потоки", 30.0, 45.0)
        ]

        expected = [
            Chunk("Сегодня изучаем Python", 0.0, 25.0),
            Chunk("Рассмотрим потоки", 30.0, 45.0)
        ]

        self.assertEqual(
            self.chunker.split(segments),
            expected
        )

    def test_max_duration(self):
        segments = [
            Segment("Первая часть", 0.0, 25.0),
            Segment("Вторая часть", 25.0, 45.0)
        ]

        expected = [
            Chunk("Первая часть", 0.0, 25.0),
            Chunk("Вторая часть", 25.0, 45.0)
        ]

        self.assertEqual(
            self.chunker.split(segments),
            expected
        )

    def test_overlap(self):
        segments = [
            Segment("Первый", 0.0, 20.0),
            Segment("Второй", 20.0, 30.0),
            Segment("Третий", 30.0, 35.0),
            Segment("Четвёртый", 35.0, 50.0)
        ]

        expected = [
            Chunk("Первый Второй Третий", 0.0, 35.0),
            Chunk("Третий Четвёртый", 30.0, 50.0)
        ]

        self.assertEqual(
            self.chunker.split(segments),
            expected
        )

    def test_min_duration(self):
        segments = [
            Segment("Привет", 0.0, 5.0),
            Segment("Изучаем Python", 10.0, 20.0)
        ]

        expected = [
            Chunk("Привет Изучаем Python", 0.0, 20.0)
        ]

        self.assertEqual(
            self.chunker.split(segments),
            expected
        )

    def test_empty_segments(self):
        self.assertEqual(self.chunker.split([]), [])

        self.assertEqual(
            self.chunker.split([Segment("   ", 0.0, 5.0)]),
            []
        )