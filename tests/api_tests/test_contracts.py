"""Соответствие фейков протоколам API (контракт с участниками 2 и 5)."""
from __future__ import annotations

from api.interfaces import SearchEngineLike, TaskManagerLike
from core.models import Lecture
from tests.api_tests.fakes import FakeSearchEngine, FakeTaskManager


def test_fake_task_manager_satisfies_protocol():
    assert isinstance(FakeTaskManager(), TaskManagerLike)


def test_fake_search_engine_satisfies_protocol():
    assert isinstance(FakeSearchEngine(), SearchEngineLike)


async def test_task_manager_lifecycle_start_stop():
    tm = FakeTaskManager()
    await tm.start()
    assert tm.started is True
    await tm.stop()
    assert tm.started is False


async def test_submit_returns_task_with_both_ids():
    tm = FakeTaskManager()
    lecture = Lecture(lecture_id="L1", file_path="uploads/L1.mp4")
    task = await tm.submit(lecture)
    assert task.task_id
    assert task.lecture.lecture_id == "L1"
    assert tm.get_status(task.task_id).value == "pending"
