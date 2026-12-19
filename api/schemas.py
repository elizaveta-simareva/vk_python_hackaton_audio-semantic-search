"""HTTP-контракт API (Pydantic-схемы)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

# Должно совпадать со значениями core.models.TaskStatus.
Status = Literal["pending", "processing", "completed", "failed"]


class SearchRequest(BaseModel):
    lecture_id: str = Field(..., min_length=1)
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=3, ge=1, le=20)

    @field_validator("lecture_id", "query")
    @classmethod
    def _strip_and_require(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Поле не должно быть пустым")
        return value


class SearchResultItem(BaseModel):
    text: str
    start: float  # секунды
    end: float  # секунды
    score: float | None = None


class SearchResponse(BaseModel):
    lecture_id: str
    query: str
    results: list[SearchResultItem]


class TaskResponse(BaseModel):
    """Ответ на загрузку файла: оба идентификатора и начальный статус."""

    task_id: str
    lecture_id: str
    status: Status
    error: str | None = None


class StatusResponse(BaseModel):
    """Ответ на запрос статуса обработки."""

    task_id: str
    status: Status
    error: str | None = None
