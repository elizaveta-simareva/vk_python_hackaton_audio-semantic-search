from unittest import TestCase
from unittest.mock import Mock, patch

from core.models import Segment
from transcription.transcriber import Transcriber


class TestTranscriber(TestCase):

    @patch("transcription.transcriber.WhisperModel")
    def test_transcribe(self, mock_model):
        transcriber = Transcriber()

        segments = [
            Mock(text="  Привет  ", start=0.0, end=2.0),
            Mock(text="Изучаем Python", start=2.0, end=5.0)
        ]

        info = Mock(language="ru", language_probability=0.98)

        mock_model.return_value.transcribe.return_value = (
            iter(segments), info
        )

        expected = [
            Segment("Привет", 0.0, 2.0),
            Segment("Изучаем Python", 2.0, 5.0)
        ]

        self.assertEqual(
            transcriber.transcribe("video.mp4"),
            expected
        )

        mock_model.return_value.transcribe.assert_called_once_with(
            "video.mp4", language=None
        )

    @patch("transcription.transcriber.WhisperModel")
    def test_english(self, mock_model):
        transcriber = Transcriber()

        segments = [
            Mock(text="Hello world", start=0.0, end=3.0)
        ]

        info = Mock(language="en", language_probability=0.99)

        mock_model.return_value.transcribe.return_value = (
            iter(segments), info
        )

        self.assertEqual(
            transcriber.transcribe("video.mp4"),
            [Segment("Hello world", 0.0, 3.0)]
        )

    @patch("transcription.transcriber.WhisperModel")
    def test_empty_segments(self, mock_model):
        transcriber = Transcriber()

        info = Mock(language="ru", language_probability=0.95)

        mock_model.return_value.transcribe.return_value = (
            iter([]), info
        )

        self.assertEqual(
            transcriber.transcribe("video.mp4"),
            []
        )

    @patch("transcription.transcriber.WhisperModel")
    def test_empty_text(self, mock_model):
        transcriber = Transcriber()

        segments = [
            Mock(text="   ", start=0.0, end=2.0),
            Mock(text="Python", start=2.0, end=5.0)
        ]

        info = Mock(language="ru", language_probability=0.98)

        mock_model.return_value.transcribe.return_value = (
            iter(segments), info
        )

        self.assertEqual(
            transcriber.transcribe("video.mp4"),
            [Segment("Python", 2.0, 5.0)]
        )