"""Протоколы зависимостей API (TaskManagerLike, SearchEngineLike)."""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from core.models import Lecture, SearchResult, Task, TaskStatus


class IndexNotFoundError(LookupError):
    """Лекция не найдена или ещё не проиндексирована."""


@runtime_checkable
class TaskManagerLike(Protocol):
    async def start(self) -> None: ...

    async def stop(self) -> None: ...

    async def submit(self, lecture: Lecture) -> Task: ...

    def get_status(self, task_id: str) -> TaskStatus: ...

    def get_task(self, task_id: str) -> Task | None: ...

    def update_status(self, task_id: str, status: TaskStatus) -> None: ...


@runtime_checkable
class SearchEngineLike(Protocol):
    def search(self, lecture_id: str, query: str, top_k: int = 3) -> list[SearchResult]: ...
