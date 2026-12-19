"""Проверки эвристики без загрузки модели."""

from unittest.mock import Mock

import numpy as np
import pytest

from core.models import Chunk
from search.embedder import ModelUnavailable
from search.search_engine import SearchEngine, statements


def model():
    # Косинус с запросом равен первой координате единичного вектора.
    def encode(texts):
        scores = {"Куда?": 1.0, "В парк.": 0.9, "Сегодня?": 0.65}
        x = np.array([scores.get(t, 0.5) for t in texts])
        return np.column_stack((x, np.sqrt(1 - x**2)))

    embedder = Mock()
    embedder.encode_documents.side_effect = encode
    embedder.encode_query.return_value = np.array([1.0, 0.0])
    return embedder


def test_skip_questions():
    assert statements("Куда? В парк. Когда? Завтра!") == "В парк. Завтра!"
    assert statements("Where? When?") == ""


def test_answer_already_follows_question():
    text = "Куда? Сначала мы пойдём в парк, а потом вернёмся домой по старой набережной."
    engine = SearchEngine(model())
    engine.build_index("a", [Chunk(text, 0, 10), Chunk("В парк.", 10, 20)])
    assert engine.search("a", "Куда?")[0].chunk.text == text


def test_without_question_mark():
    engine = SearchEngine(model())
    engine.build_index("a", [Chunk("В парк.", 0, 5), Chunk("Сегодня.", 5, 10)])
    assert engine.search("a", "В парк")[0].chunk.start == 0


@pytest.mark.parametrize("distance", [1, 2, 3, 4])
def test_three_following_chunks(distance):
    engine = SearchEngine(model())
    texts = ["Куда?"] + ["Сегодня?"] * (distance - 1) + ["В парк."]
    chunks = [Chunk(text, i, i + 1) for i, text in enumerate(texts)]
    engine.build_index("a", chunks)
    hits = engine.search("a", "Куда?", 10)
    assert hits[0].chunk == (chunks[-1] if distance <= 3 else chunks[0])
    assert len({hit.chunk.start for hit in hits}) == len(chunks)
    assert hits[:1] == engine.search("a", "Куда?", 1)


def test_no_jump_across_pause_or_topic():
    engine = SearchEngine(model())
    for following in [Chunk("В парк.", 9, 10), Chunk("Другой предмет.", 1, 2)]:
        engine.build_index("a", [Chunk("Куда?", 0, 1), following])
        assert engine.search("a", "Куда?")[0].chunk.start == 0


def test_cache_isolation_and_reindex():
    engine = SearchEngine(model())
    engine.build_index("a", [Chunk("Куда?", 0, 1), Chunk("В парк.", 1, 2)])
    hit = engine.search("a", "Куда?")[0]
    hit.chunk.text = "изменено"
    assert engine.search("a", "Куда?")[0].chunk.text == "В парк."
    engine.build_index("a", [Chunk("Куда?", 5, 6)])
    assert engine.search("a", "Куда?")[0].chunk.start == 5


@pytest.mark.parametrize("semantic", [False, True])
def test_lexical_fallback(semantic):
    embedder = model()
    embedder.encode_documents.side_effect = ModelUnavailable("offline")
    engine = SearchEngine(embedder, semantic=semantic)
    engine.build_index("a", [Chunk("Музей?", 0, 1), Chunk("В парк.", 1, 2)])
    assert engine.search("a", "Музей")[0].chunk.start == 0
    embedder.encode_query.assert_not_called()
