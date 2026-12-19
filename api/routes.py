"""Обработчики REST API."""
from __future__ import annotations

import asyncio
import json
import uuid

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from core.models import Lecture, Task, TaskStatus

from . import deps
from .file_manager import FileManager
from .interfaces import IndexNotFoundError, SearchEngineLike, TaskManagerLike
from .schemas import SearchRequest, SearchResponse, SearchResultItem, StatusResponse, TaskResponse

router = APIRouter(prefix="/api", tags=["lectures"])

_TERMINAL = {TaskStatus.COMPLETED.value, TaskStatus.FAILED.value}


def _status_str(status: TaskStatus | str) -> str:
    """Приводит TaskStatus (enum) или строку к строковому значению."""
    return getattr(status, "value", status)


def _get_error(task_manager: TaskManagerLike, task_id: str) -> str | None:
    """Достаёт task.error, если TaskManager умеет отдавать Task."""
    get_task = getattr(task_manager, "get_task", None)
    if get_task is None:
        return None
    try:
        task = get_task(task_id)
    except KeyError:
        return None
    return getattr(task, "error", None) if task is not None else None


@router.post("/lectures", response_model=TaskResponse, status_code=202)
async def upload_video(
    file: UploadFile = File(...),
    file_manager: FileManager = Depends(deps.get_file_manager),
    task_manager: TaskManagerLike = Depends(deps.get_task_manager),
) -> TaskResponse:
    """Принимает файл лекции, сохраняет его и ставит задачу в очередь."""
    lecture_id = uuid.uuid4().hex
    path = await file_manager.save_file(file, lecture_id)
    lecture = Lecture(lecture_id=lecture_id, file_path=str(path))
    task: Task = await task_manager.submit(lecture)
    return TaskResponse(
        task_id=task.task_id,
        lecture_id=lecture_id,
        status=_status_str(task.status),
    )


@router.get("/tasks/{task_id}", response_model=StatusResponse)
async def get_status(
    task_id: str,
    task_manager: TaskManagerLike = Depends(deps.get_task_manager),
) -> StatusResponse:
    """Возвращает текущий статус задачи обработки."""
    try:
        status = task_manager.get_status(task_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Задача не найдена")
    return StatusResponse(
        task_id=task_id,
        status=_status_str(status),
        error=_get_error(task_manager, task_id),
    )


@router.post("/search", response_model=SearchResponse)
async def search_lecture(
    request: SearchRequest,
    search_engine: SearchEngineLike = Depends(deps.get_search_engine),
) -> SearchResponse:
    """Ищет по лекции цитаты, релевантные вопросу."""
    try:
        results = await asyncio.to_thread(
            search_engine.search, request.lecture_id, request.query, request.top_k
        )
    except IndexNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc) or "Индекс лекции не найден")
    except LookupError:
        raise HTTPException(status_code=404, detail="Индекс лекции не найден")
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc) or "Некорректный поисковый запрос")

    items = [
        SearchResultItem(text=r.chunk.text, start=r.chunk.start, end=r.chunk.end, score=r.score)
        for r in results
    ]
    return SearchResponse(lecture_id=request.lecture_id, query=request.query, results=items)


@router.get("/tasks/{task_id}/stream")
async def stream_status(
    task_id: str,
    task_manager: TaskManagerLike = Depends(deps.get_task_manager),
):
    """Стримит статус задачи через Server-Sent Events до завершения."""
    try:
        task_manager.get_status(task_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Задача не найдена")

    async def event_source():
        while True:
            status = _status_str(task_manager.get_status(task_id))
            payload = {"task_id": task_id, "status": status}
            error = _get_error(task_manager, task_id)
            if error:
                payload["error"] = error
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
            if status in _TERMINAL:
                break
            await asyncio.sleep(0.5)

    return StreamingResponse(event_source(), media_type="text/event-stream")
