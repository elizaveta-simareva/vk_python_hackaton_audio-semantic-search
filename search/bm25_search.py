"""Поиск по фрагментам лекции с помощью Okapi BM25."""

import re
from collections import Counter
from math import log1p

_K1 = 1.5
_B = 0.75
_STOP_WORDS = (
    "а без бы был была были было в во вот для до его если же и из или как "
    "какой когда ли на не но о от по после почему при с со так то у через "
    "чем что чтобы это я мы вы ты они он она их ему нас нам них уже да ну "
    "есть будет где можно какие который этом тут там мне "
    "a an the and or that to with of on in at by from for this it my your "
    "i you we is are was be do does did have can how what where when why which"
)
_STOP = frozenset(_STOP_WORDS.split())
_WORD = re.compile(r"\w+(?:\.\w+)*(?:\+\+|#)?")


def tokenize(text: str) -> list[str]:
    """Сохраняет повторы, служебные слова и имена вроде asyncio.run."""
    return _WORD.findall(text.casefold().replace("ё", "е"))


def _terms(text: str):
    """Сохраняет полное имя метода и отдельные части для поиска."""
    for word in tokenize(text):
        yield word
        if "." in word:
            yield from word.split(".")


class BM25Search:
    """Индекс фрагментов с положительным IDF даже для частых слов."""

    def __init__(self, texts: list[str]):
        self.counts = [Counter(_terms(text)) for text in texts]
        df = Counter(term for doc in self.counts for term in doc)
        n = len(texts)
        self.idf = {
            term: log1p((n - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }
        lengths = [sum(doc.values()) for doc in self.counts]
        avg_length = sum(lengths) / max(n, 1) or 1.0
        self.norm = [
            _K1 * (1 - _B + _B * length / avg_length) for length in lengths
        ]

    def search(self, query: str, top_k: int) -> list[int]:
        """При равных оценках сохраняет порядок фрагментов лекции."""
        if top_k <= 0:
            return []
        terms = set(_terms(query))
        # Отдельные слова вроде for и in могут быть ключевыми словами Python.
        if len(terms) > 1:
            terms -= _STOP
        terms &= self.idf.keys()
        if not terms:
            return []
        scores = []
        for i, doc in enumerate(self.counts):
            score = sum(
                self.idf[t] * doc[t] * (_K1 + 1) / (doc[t] + self.norm[i])
                for t in sorted(doc.keys() & terms)
            )
            if score > 0:
                scores.append((i, score))
        scores.sort(key=lambda pair: -pair[1])
        return [i for i, _ in scores[:top_k]]
