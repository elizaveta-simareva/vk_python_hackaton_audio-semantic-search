"""Dependency-провайдеры FastAPI.

Единственный экземпляр TaskManager и SearchEngine кладётся в app.state
в create_app(). Роутеры достают их через эти зависимости.
"""
from __future__ import annotations

from fastapi import Request

from .interfaces import SearchEngineLike, TaskManagerLike


def get_task_manager(request: Request) -> TaskManagerLike:
    return request.app.state.task_manager


def get_search_engine(request: Request) -> SearchEngineLike:
    return request.app.state.search_engine


def get_file_manager(request: Request):
    return request.app.state.file_manager
