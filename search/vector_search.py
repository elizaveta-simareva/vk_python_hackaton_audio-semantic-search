"""Поиск по косинусному сходству в пределах одной лекции."""

import numpy as np


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


class VectorSearch:
    """Хранит нормированные векторы фрагментов лекции."""

    def __init__(self, vectors: np.ndarray):
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2:
            raise ValueError("Ожидается матрица векторов")
        self.matrix = _normalize(vectors)

    def search(self, query_vector: np.ndarray, top_k: int) -> list[int]:
        """Возвращает индексы фрагментов в порядке убывания сходства."""
        if top_k <= 0 or len(self.matrix) == 0:
            return []

        query = np.asarray(query_vector, dtype=np.float32)
        if query.shape != (self.matrix.shape[1],):
            raise ValueError(
                "Размерность запроса не совпадает с размерностью векторов"
            )
        if not np.any(query):
            return []
        scores = self.matrix @ _normalize(query)
        # При равных оценках сохраняем порядок фрагментов в лекции.
        return np.argsort(-scores, kind="stable")[:top_k].tolist()
