"""Точка входа: собирает API, очередь задач и пайплайн обработки.

Запуск:
    pip install -r requirements.txt
    uvicorn main:app --host 127.0.0.1 --port 8000
    # UI: http://127.0.0.1:8000/  Swagger: http://127.0.0.1:8000/docs

Переменные окружения:
    LECTURE_SEARCH_SEMANTIC          — 1 для E5 и BM25 (по умолчанию), 0 для BM25
    LECTURE_SEARCH_WHISPER_MODEL     — размер модели Whisper (по умолчанию small)
    LECTURE_SEARCH_WORKERS           — число воркеров обработки
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager

from api.app import create_app
from core.logger import setup_logging
from core.pipeline import Pipeline
from search import IndexBuilder, SearchEngine
from transcription.chunker import TextChunker
from transcription.transcriber import Transcriber
from workers.task_manager import TaskManager


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def build_app():
    setup_logging()

    semantic = os.getenv("LECTURE_SEARCH_SEMANTIC", "1") == "1"
    model_size = os.getenv("LECTURE_SEARCH_WHISPER_MODEL", "small")
    num_workers = _env_int("LECTURE_SEARCH_WORKERS", 1)

    engine = SearchEngine(semantic=semantic)

    pipeline = Pipeline()
    pipeline.add_step(Transcriber(model_size=model_size, device="cpu"))
    pipeline.add_step(TextChunker())
    pipeline.add_step(IndexBuilder(engine))

    task_manager = TaskManager(pipeline, num_workers=num_workers)

    @asynccontextmanager
    async def lifespan(app):
        await task_manager.start()
        try:
            yield
        finally:
            await task_manager.stop()

    return create_app(
        task_manager=task_manager,
        search_engine=engine,
        lifespan=lifespan,
    )


app = build_app()
