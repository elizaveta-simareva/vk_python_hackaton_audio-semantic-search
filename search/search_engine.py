"""Индексация лекций и поиск цитат для API."""

import logging
from dataclasses import replace
from functools import lru_cache
from threading import Lock

import numpy as np

from core.base import PipelineStep
from core.models import Chunk, PipelineContext, SearchResult

from .bm25_search import BM25Search, tokenize
from .embedder import Embedder, ModelUnavailable
from .reranker import Reranker, fuse_rankings
from .vector_search import VectorSearch

logger = logging.getLogger(__name__)


class IndexNotFoundError(KeyError):
    """Индекс лекции ещё не создан."""


def with_context(chunks, vectors):
    """Учитываем соседние фразы, если пауза между ними не больше 5 секунд."""
    vectors = np.asarray(vectors, dtype=np.float32)
    result = vectors.copy()
    for i, (a, b) in enumerate(zip(chunks, chunks[1:])):
        if a.start <= b.start <= a.end + 5:
            result[i] += 0.15 * vectors[i + 1]
            result[i + 1] += 0.15 * vectors[i]
    return result


class SearchEngine:
    def __init__(self, embedder: Embedder | None = None, *, semantic: bool = True):
        self._embedder = embedder if embedder is not None else Embedder()
        self._semantic = semantic
        self._indexes = {}
        self._lock = Lock()

    def build_index(self, lecture_id: str, chunks: list[Chunk]) -> None:
        if not lecture_id.strip():
            raise ValueError("Нужен идентификатор лекции")

        items = [replace(c) for c in chunks if c.text.strip()]
        texts = [c.text for c in items]
        bm25 = BM25Search(texts)
        vectors = None
        if self._semantic and texts:
            try:
                matrix = self._embedder.encode_documents(texts)
                if len(matrix) != len(items):
                    raise ValueError("Число векторов не совпадает с числом цитат")
                vectors = VectorSearch(with_context(items, matrix))
            except ModelUnavailable as exc:
                logger.warning("Для лекции %s доступен только BM25. %s", lecture_id, exc)

        # У каждой лекции свой кэш. При переиндексации он заменяется вместе с индексом.
        @lru_cache(maxsize=128)
        def find(query, top_k):
            if not items or not tokenize(query):
                return []
            semantic = []
            if vectors is not None:
                vector = self._embedder.encode_query(query)
                semantic = vectors.search(vector, len(items))
            lexical = bm25.search(query, len(items))
            scores = fuse_rankings(semantic, lexical, weights=(1, 0.5), k=10)
            hits = [SearchResult(items[i], score) for i, score in scores.items()]
            return Reranker().rerank(query, hits, top_k=top_k)

        with self._lock:
            self._indexes[lecture_id] = find

    def search(self, lecture_id: str, query: str, top_k: int = 3) -> list[SearchResult]:
        if not query.strip() or type(top_k) is not int or top_k < 1:
            raise ValueError("Нужны непустой запрос и положительный top_k")
        with self._lock:
            find = self._indexes.get(lecture_id)
        if find is None:
            raise IndexNotFoundError(lecture_id)
        return [SearchResult(replace(h.chunk), h.score) for h in find(query, top_k)]


class IndexBuilder(PipelineStep):
    """Последний этап пайплайна после TextChunker."""

    def __init__(self, engine: SearchEngine) -> None:
        self.engine = engine

    def process(self, context: PipelineContext) -> PipelineContext:
        self.engine.build_index(context.lecture.lecture_id, context.chunks)
        return context
