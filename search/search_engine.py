"""Индексация лекций и поиск цитат для API."""

import logging
from dataclasses import dataclass, replace
from threading import Lock

from core.base import PipelineStep
from core.models import Chunk, PipelineContext, SearchResult

from .bm25_search import BM25Search, tokenize
from .embedder import Embedder, ModelUnavailable
from .reranker import Reranker, fuse_rankings
from .vector_search import VectorSearch

logger = logging.getLogger(__name__)


class IndexNotFoundError(KeyError):
    """Индекс лекции ещё не создан."""


@dataclass(frozen=True)
class _LectureIndex:
    chunks: tuple[Chunk, ...]
    bm25: BM25Search
    vectors: VectorSearch | None


class SearchEngine:
    """Хранит отдельный индекс для каждой лекции в памяти процесса."""

    def __init__(
        self, embedder: Embedder | None = None, *, semantic: bool = True
    ) -> None:
        self._embedder = embedder if embedder is not None else Embedder()
        self._semantic = semantic
        self._reranker = Reranker()
        self._indexes: dict[str, _LectureIndex] = {}
        self._lock = Lock()

    def build_index(self, lecture_id: str, chunks: list[Chunk]) -> None:
        """Строит индекс заново, пока старый остаётся доступен для поиска."""
        if not lecture_id.strip():
            raise ValueError("Нужен идентификатор лекции")

        # Копируем фрагменты, чтобы изменения контекста не затронули индекс.
        snapshot = tuple(replace(c) for c in chunks if c.text.strip())
        texts = [c.text for c in snapshot]
        bm25 = BM25Search(texts)
        vectors = None
        if self._semantic and texts:
            try:
                matrix = self._embedder.encode_documents(texts)
                if len(matrix) != len(texts):
                    raise ValueError(
                        "Число векторов не совпадает с числом цитат"
                    )
                vectors = VectorSearch(matrix)
            except ModelUnavailable as exc:
                logger.warning(
                    "Для лекции %s доступен только BM25. %s", lecture_id, exc
                )

        # Под блокировкой меняем только ссылку на готовый индекс.
        index = _LectureIndex(snapshot, bm25, vectors)
        with self._lock:
            self._indexes[lecture_id] = index
        logger.info(
            "Лекция %s проиндексирована, фрагментов %d", lecture_id, len(texts)
        )

    def search(
        self, lecture_id: str, query: str, top_k: int = 3
    ) -> list[SearchResult]:
        """Возвращает до top_k исходных цитат с таймкодами в секундах."""
        if not query.strip():
            raise ValueError("Нужен непустой запрос")
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k должен быть положительным целым числом")

        with self._lock:
            index = self._indexes.get(lecture_id)
        if index is None:
            raise IndexNotFoundError(lecture_id)
        if not index.chunks or not tokenize(query):
            return []

        # Учитываем всю лекцию. Ограничиваем только готовую выдачу.
        size = len(index.chunks)
        lexical = index.bm25.search(query, size)
        semantic = []
        if index.vectors is not None:
            vector = self._embedder.encode_query(query)
            semantic = index.vectors.search(vector, size)

        scores = fuse_rankings(lexical, semantic)
        candidates = [
            SearchResult(index.chunks[i], score) for i, score in scores.items()
        ]
        ranked = self._reranker.rerank(query, candidates, top_k=top_k)
        return [SearchResult(replace(r.chunk), r.score) for r in ranked]


class IndexBuilder(PipelineStep):
    """Последний этап пайплайна после TextChunker."""

    def __init__(self, engine: SearchEngine) -> None:
        self.engine = engine

    def process(self, context: PipelineContext) -> PipelineContext:
        self.engine.build_index(context.lecture.lecture_id, context.chunks)
        return context
