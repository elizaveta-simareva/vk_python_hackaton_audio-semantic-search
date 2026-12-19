"""Объединение поисковой выдачи и отбор цитат из лекции."""

from core.models import Chunk, SearchResult

from .bm25_search import tokenize


def fuse_rankings(*rankings: list[int], weights=None, k=60) -> dict[int, float]:
    """Суммируем вклад каждого списка с учётом его веса и позиции цитаты."""
    scores: dict[int, float] = {}
    if weights is None:
        weights = [1] * len(rankings)
    for ranking, weight in zip(rankings, weights, strict=True):
        for rank, index in enumerate(dict.fromkeys(ranking), start=1):
            scores[index] = scores.get(index, 0.0) + weight / (k + rank)
    return scores


def _same_moment(a: Chunk, b: Chunk) -> bool:
    """Считаем одним моментом перекрытие от 70% короткого фрагмента."""
    if a.start == b.start and a.end == b.end:
        return True
    shared = min(a.end, b.end) - max(a.start, b.start)
    shorter = min(a.end - a.start, b.end - b.start)
    return shorter > 0 and shared >= 0.7 * shorter


class Reranker:
    def rerank(
        self,
        query: str,
        candidates: list[SearchResult],
        *,
        top_k: int | None = None,
    ) -> list[SearchResult]:
        """Добавляем 10% за точную фразу и удаляем повторы одного момента."""
        phrase = " ".join(tokenize(query))
        target = f" {phrase} "
        ranked = []
        for item in candidates:
            text = " ".join(tokenize(item.chunk.text))
            score = item.score
            if phrase and target in f" {text} ":
                score *= 1.1
            ranked.append(SearchResult(item.chunk, score))

        ranked.sort(
            key=lambda r: (-r.score, r.chunk.start, r.chunk.end, r.chunk.text)
        )
        kept: list[SearchResult] = []
        for result in ranked:
            if not any(
                _same_moment(result.chunk, other.chunk) for other in kept
            ):
                kept.append(result)
                if len(kept) == top_k:
                    break
        return kept
