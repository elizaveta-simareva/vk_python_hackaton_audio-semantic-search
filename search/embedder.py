"""Текстовые эмбеддинги multilingual-e5-small на CPU."""

import os
from itertools import islice
from pathlib import Path
from threading import Lock

import numpy as np

_BATCH_SIZE = 8
_WINDOW = 512  # Размер окна модели. Длинные тексты обрабатываем по частям.
_REPO = "intfloat/multilingual-e5-small"
_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
_MODEL = "model_qint8_avx512_vnni.onnx"
_DEFAULT_DIR = (
    Path(__file__).resolve().parents[1] / ".models" / "multilingual-e5-small"
)


class ModelUnavailable(RuntimeError):
    """Не удалось загрузить модель или среду ONNX."""


def _file(directory: Path, name: str) -> str:
    """Берём локальный файл, при необходимости скачиваем его один раз."""
    path = directory / "onnx" / name
    if path.is_file():
        return str(path)
    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        _REPO, f"onnx/{name}", revision=_REVISION, local_dir=str(directory)
    )


class Embedder:
    """Загружает E5 при первом непустом пакете текстов."""

    def __init__(self, model_dir=None):
        directory = (
            model_dir or os.getenv("LECTURE_SEARCH_MODEL_DIR") or _DEFAULT_DIR
        )
        self.directory = Path(directory)
        self._lock = Lock()
        self._session = None

    def _load(self) -> None:
        # API и обработчик лекций могут одновременно запросить модель.
        with self._lock:
            if self._session is not None:
                return
            try:
                import onnxruntime as ort
                from tokenizers import Tokenizer

                tokenizer = Tokenizer.from_file(
                    _file(self.directory, "tokenizer.json")
                )
                tokenizer.no_padding()
                tokenizer.no_truncation()
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = min(os.cpu_count() or 1, 4)
                self._tokenizer = tokenizer
                self._session = ort.InferenceSession(
                    _file(self.directory, _MODEL),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
            except Exception as exc:
                raise ModelUnavailable(
                    f"Не удалось загрузить {_REPO} из {self.directory}"
                ) from exc

    def _windows(self, texts: list[str], prefix: str):
        """Добавляем префикс E5 и служебные токены в каждое окно."""
        header = self._tokenizer.encode(prefix).ids
        end = header.pop()
        width = _WINDOW - len(header) - 1
        for i in sorted(range(len(texts)), key=lambda j: len(texts[j])):
            tokens = self._tokenizer.encode(
                texts[i], add_special_tokens=False
            ).ids
            for start in range(0, max(1, len(tokens)), width):
                stop = start + width
                yield i, header + tokens[start:stop] + [end]

    def _encode(self, texts: list[str], prefix: str) -> np.ndarray:
        matrix = np.zeros((len(texts), 384), dtype=np.float32)
        if not texts:
            return matrix

        self._load()
        windows = self._windows(texts, prefix)
        counts = np.zeros(len(texts), dtype=np.int64)
        while batch := list(islice(windows, _BATCH_SIZE)):
            width = max(len(ids) for _, ids in batch)
            pad = self._tokenizer.token_to_id("<pad>")
            tokens = np.full((len(batch), width), pad, dtype=np.int64)
            mask = np.zeros_like(tokens)
            for row, (_, ids) in enumerate(batch):
                tokens[row, : len(ids)] = ids
                mask[row, : len(ids)] = 1

            inputs = {
                "input_ids": tokens,
                "attention_mask": mask,
                "token_type_ids": np.zeros_like(tokens),
            }
            hidden = self._session.run(["last_hidden_state"], inputs)[0]
            # Усредняем по всем окнам каждого текста, пропуская заполнители.
            for row, (i, ids) in enumerate(batch):
                matrix[i] += hidden[row, : len(ids)].sum(axis=0)
                counts[i] += len(ids)
        matrix /= counts[:, None]
        return matrix

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        """Возвращает по одному вектору из 384 чисел на каждый фрагмент."""
        return self._encode(texts, "passage:")

    def encode_query(self, query: str) -> np.ndarray:
        """Кодирует запрос с префиксом E5 для поиска."""
        return self._encode([query], "query:")[0]
