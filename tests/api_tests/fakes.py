"""Фейковые TaskManager и SearchEngine для разработки и тестов.

Нужны, пока участники 2 и 5 не отдали свои модули. Позволяют гонять API
изолированно. Не попадают в прод-код.
"""
from __future__ import annotations

import uuid

from api.interfaces import IndexNotFoundError
from core.models import Chunk, Lecture, SearchResult, Task, TaskStatus


class FakeTaskManager:
    def __init__(self) -> None:
        self.tasks: dict[str, Task] = {}
        self.started = False

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.started = False

    async def submit(self, lecture: Lecture) -> Task:
        task = Task(task_id=f"task-{uuid.uuid4().hex[:12]}", lecture=lecture)
        self.tasks[task.task_id] = task
        return task

    def get_status(self, task_id: str) -> TaskStatus:
        return self.tasks[task_id].status  # KeyError, если задачи нет

    def get_task(self, task_id: str) -> Task | None:
        return self.tasks.get(task_id)

    def update_status(self, task_id: str, status: TaskStatus | str) -> None:
        self.tasks[task_id].status = (
            status if isinstance(status, TaskStatus) else TaskStatus(status)
        )

    # --- вспомогательные методы для тестов ---
    def complete(self, task_id: str) -> None:
        self.update_status(task_id, TaskStatus.COMPLETED)

    def fail(self, task_id: str, error: str | None = None) -> None:
        task = self.tasks[task_id]
        task.status = TaskStatus.FAILED
        if error is not None:
            task.error = error


class FakeSearchEngine:
    def __init__(self) -> None:
        self.indexed: dict[str, list[SearchResult]] = {}

    def index(self, lecture_id: str, results: list[SearchResult]) -> None:
        self.indexed[lecture_id] = results

    def search(self, lecture_id: str, query: str, top_k: int = 3) -> list[SearchResult]:
        if lecture_id not in self.indexed:
            raise IndexNotFoundError(f"Лекция {lecture_id} не проиндексирована")
        return self.indexed[lecture_id][:top_k]


def make_result(text: str, start: float, end: float, score: float = 0.9) -> SearchResult:
    return SearchResult(chunk=Chunk(text=text, start=start, end=end), score=score)
