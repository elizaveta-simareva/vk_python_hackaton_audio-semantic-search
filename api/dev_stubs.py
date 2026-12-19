"""Dev-заглушка TaskManager для локального запуска интерфейса.

Имитирует обработку лекции: submit -> processing -> индексация демо-чанков
в реальный SearchEngine -> completed. SearchEngine приходит из search/.
В прод-код не попадает.
"""
from __future__ import annotations

import asyncio
import uuid
from typing import Protocol, runtime_checkable

from core.models import Chunk, Lecture, Task, TaskStatus

# Демо-чанки, которые попадают в индекс после "обработки" лекции.
DEMO_CHUNKS: list[tuple[str, float, float]] = [
    ("GIL — глобальная блокировка интерпретатора, ограничивает выполнение байткода одним потоком.", 12.0, 18.5),
    ("Из-за GIL чистый Python не распараллеливает CPU-bound задачи, помогает multiprocessing.", 45.0, 52.0),
    ("Асинхронность через asyncio помогает для I/O-bound задач, а не для CPU-bound.", 90.0, 96.5),
    ("Словари в Python сохраняют порядок вставки с версии 3.7.", 130.0, 136.0),
]


@runtime_checkable
class IndexableEngineLike(Protocol):
    def build_index(self, lecture_id: str, chunks: list[Chunk]) -> None: ...


class DevTaskManager:
    """Автоматически проводит задачу pending -> processing -> completed."""

    def __init__(self, engine: IndexableEngineLike, processing_delay: float = 1.5) -> None:
        self.engine = engine
        self.processing_delay = processing_delay
        self.tasks: dict[str, Task] = {}
        self.started = False

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.started = False

    async def submit(self, lecture: Lecture) -> Task:
        task = Task(task_id=f"task-{uuid.uuid4().hex[:12]}", lecture=lecture)
        self.tasks[task.task_id] = task
        asyncio.create_task(self._process(task))
        return task

    async def _process(self, task: Task) -> None:
        task.status = TaskStatus.PROCESSING
        await asyncio.sleep(self.processing_delay)
        chunks = [Chunk(text=text, start=start, end=end) for text, start, end in DEMO_CHUNKS]
        self.engine.build_index(task.lecture.lecture_id, chunks)
        task.status = TaskStatus.COMPLETED

    def get_status(self, task_id: str) -> TaskStatus:
        return self.tasks[task_id].status  # KeyError, если задачи нет

    def get_task(self, task_id: str) -> Task | None:
        return self.tasks.get(task_id)

    def update_status(self, task_id: str, status: TaskStatus) -> None:
        self.tasks[task_id].status = status
