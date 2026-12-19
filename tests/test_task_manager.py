"""TaskManager contract, lifecycle, concurrency and backpressure tests."""

import asyncio
import threading
import unittest
from unittest.mock import Mock, patch

from core.models import Lecture, Task, TaskStatus
from core.pipeline import Pipeline
from workers.task_manager import TaskManager


TIMEOUT = 5.0
THREAD_TIMEOUT = 10.0


def make_lecture(number: int = 1) -> Lecture:
    return Lecture(
        lecture_id=f"lecture-{number}",
        file_path=f"lecture-{number}.mp4",
    )


class TestTaskManager(unittest.IsolatedAsyncioTestCase):
    async def make_manager(self, num_workers=1, maxsize=0):
        pipeline = Mock(spec=Pipeline)
        pipeline.run.side_effect = lambda context: context
        manager = TaskManager(
            pipeline=pipeline,
            num_workers=num_workers,
            maxsize=maxsize,
        )
        await manager.start()
        self.addAsyncCleanup(self.stop_manager, manager)
        return manager, pipeline

    @staticmethod
    async def stop_manager(manager):
        await asyncio.wait_for(manager.stop(), TIMEOUT)

    async def test_invalid_worker_count(self):
        for count in (0, -1):
            with self.subTest(count=count):
                with self.assertRaises(ValueError):
                    TaskManager(pipeline=Pipeline(), num_workers=count)

    async def test_unknown_task_contract(self):
        manager = TaskManager(pipeline=Pipeline())
        self.assertIsNone(manager.get_task("unknown"))
        with self.assertRaises(KeyError):
            manager.get_status("unknown")
        with self.assertRaises(KeyError):
            manager.update_status("unknown", TaskStatus.FAILED, "error")

    async def test_submit_before_start_is_rejected(self):
        manager = TaskManager(pipeline=Pipeline())
        with self.assertRaisesRegex(RuntimeError, "not running"):
            await manager.submit(make_lecture())

    async def test_submit_creates_unique_registered_tasks(self):
        manager, _ = await self.make_manager()
        lecture = make_lecture()
        first = await manager.submit(lecture)
        second = await manager.submit(lecture)

        self.assertIsInstance(first, Task)
        self.assertNotEqual(first.task_id, second.task_id)
        self.assertIs(first.lecture, lecture)
        self.assertIs(second.lecture, lecture)
        self.assertIs(manager.get_task(first.task_id), first)
        self.assertIs(manager.get_task(second.task_id), second)
        self.assertIs(manager.get_status(first.task_id), TaskStatus.PENDING)
        self.assertIsNone(first.error)

        await self.stop_manager(manager)
        self.assertIs(first.status, TaskStatus.COMPLETED)
        self.assertIs(second.status, TaskStatus.COMPLETED)

    async def test_update_status_sets_and_clears_error(self):
        manager, _ = await self.make_manager()
        task = await manager.submit(make_lecture())

        manager.update_status(task.task_id, TaskStatus.FAILED, "test error")
        self.assertIs(manager.get_status(task.task_id), TaskStatus.FAILED)
        self.assertEqual(task.error, "test error")

        manager.update_status(task.task_id, TaskStatus.PENDING)
        self.assertIs(task.status, TaskStatus.PENDING)
        self.assertIsNone(task.error)

    async def test_stop_drains_queue_and_preserves_task_statuses(self):
        manager, pipeline = await self.make_manager()
        tasks = [await manager.submit(make_lecture(i)) for i in range(4)]

        await self.stop_manager(manager)

        self.assertEqual(pipeline.run.call_count, 4)
        for task in tasks:
            self.assertIs(manager.get_status(task.task_id), TaskStatus.COMPLETED)
            self.assertIsNone(task.error)
        with self.assertRaises(RuntimeError):
            await manager.submit(make_lecture())

    async def test_failed_task_does_not_stop_processing(self):
        manager, pipeline = await self.make_manager()
        pipeline.run.side_effect = [ValueError("bad media"), None]
        first = await manager.submit(make_lecture(1))
        second = await manager.submit(make_lecture(2))

        with self.assertLogs("workers.worker", level="ERROR"):
            await self.stop_manager(manager)

        self.assertIs(first.status, TaskStatus.FAILED)
        self.assertEqual(first.error, "bad media")
        self.assertIs(second.status, TaskStatus.COMPLETED)
        self.assertIsNone(second.error)

    async def test_repeated_start_and_stop_and_restart(self):
        manager, pipeline = await self.make_manager()
        await manager.start()

        first = await manager.submit(make_lecture(1))
        await self.stop_manager(manager)
        await self.stop_manager(manager)
        self.assertIs(first.status, TaskStatus.COMPLETED)

        await manager.start()
        second = await manager.submit(make_lecture(2))
        await self.stop_manager(manager)

        self.assertIs(second.status, TaskStatus.COMPLETED)
        self.assertIs(manager.get_task(first.task_id), first)
        self.assertEqual(pipeline.run.call_count, 2)

    async def test_processing_status_and_event_loop_remain_responsive(self):
        manager, pipeline = await self.make_manager()
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        release = threading.Event()

        def process(context):
            loop.call_soon_threadsafe(started.set)
            if not release.wait(THREAD_TIMEOUT):
                raise TimeoutError("test release was not signalled")
            return context

        pipeline.run.side_effect = process
        try:
            task = await manager.submit(make_lecture())
            await asyncio.wait_for(started.wait(), TIMEOUT)
            self.assertIs(task.status, TaskStatus.PROCESSING)

            # The event loop continues accepting tasks while the thread waits.
            queued = await asyncio.wait_for(
                manager.submit(make_lecture(2)), TIMEOUT
            )
            self.assertIs(queued.status, TaskStatus.PENDING)
        finally:
            release.set()

        await self.stop_manager(manager)
        self.assertIs(task.status, TaskStatus.COMPLETED)
        self.assertIs(queued.status, TaskStatus.COMPLETED)

    async def test_two_workers_run_concurrently_and_respect_limit(self):
        manager, pipeline = await self.make_manager(num_workers=2)
        loop = asyncio.get_running_loop()
        two_running = asyncio.Event()
        release = threading.Event()
        lock = threading.Lock()
        active = 0
        peak = 0

        def process(context):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
                if active == 2:
                    loop.call_soon_threadsafe(two_running.set)
            try:
                if not release.wait(THREAD_TIMEOUT):
                    raise TimeoutError("test release was not signalled")
                return context
            finally:
                with lock:
                    active -= 1

        pipeline.run.side_effect = process

        try:
            tasks = [await manager.submit(make_lecture(i)) for i in range(4)]
            await asyncio.wait_for(two_running.wait(), TIMEOUT)
            with lock:
                self.assertEqual(active, 2)
            self.assertEqual(
                sum(task.status is TaskStatus.PROCESSING for task in tasks), 2
            )
            self.assertEqual(
                sum(task.status is TaskStatus.PENDING for task in tasks), 2
            )
        finally:
            release.set()

        await self.stop_manager(manager)
        with lock:
            self.assertEqual(peak, 2)
            self.assertEqual(active, 0)
        self.assertTrue(
            all(task.status is TaskStatus.COMPLETED for task in tasks)
        )

    async def test_stop_waits_for_active_and_pending_tasks(self):
        manager, pipeline = await self.make_manager()
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        release = threading.Event()

        def process(context):
            loop.call_soon_threadsafe(started.set)
            if not release.wait(THREAD_TIMEOUT):
                raise TimeoutError("test release was not signalled")
            return context

        pipeline.run.side_effect = process
        stop_task = None
        try:
            first = await manager.submit(make_lecture(1))
            await asyncio.wait_for(started.wait(), TIMEOUT)
            second = await manager.submit(make_lecture(2))

            stop_task = asyncio.create_task(manager.stop())
            await asyncio.sleep(0)
            self.assertFalse(stop_task.done())
            self.assertIs(first.status, TaskStatus.PROCESSING)
            self.assertIs(second.status, TaskStatus.PENDING)
        finally:
            release.set()
            if stop_task is not None:
                await asyncio.wait_for(stop_task, TIMEOUT)

        self.assertIs(first.status, TaskStatus.COMPLETED)
        self.assertIs(second.status, TaskStatus.COMPLETED)
        self.assertEqual(pipeline.run.call_count, 2)

    async def test_cancelled_submit_to_full_queue_is_unregistered(self):
        manager, pipeline = await self.make_manager(maxsize=1)
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        release = threading.Event()

        def process(context):
            loop.call_soon_threadsafe(started.set)
            if not release.wait(THREAD_TIMEOUT):
                raise TimeoutError("test release was not signalled")
            return context

        pipeline.run.side_effect = process
        pending_submit = None

        try:
            first = await manager.submit(make_lecture(1))
            await asyncio.wait_for(started.wait(), TIMEOUT)
            second = await manager.submit(make_lecture(2))

            # A deterministic id allows checking the cancelled registration.
            with patch("workers.task_manager.uuid4", return_value="cancelled"):
                pending_submit = asyncio.create_task(
                    manager.submit(make_lecture(3))
                )
                await asyncio.sleep(0)

                self.assertFalse(pending_submit.done())
                self.assertIsNotNone(manager.get_task("cancelled"))

                pending_submit.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await pending_submit

            self.assertIsNone(manager.get_task("cancelled"))
        finally:
            if pending_submit is not None and not pending_submit.done():
                pending_submit.cancel()
                await asyncio.gather(pending_submit, return_exceptions=True)
            release.set()

        await self.stop_manager(manager)
        self.assertIs(first.status, TaskStatus.COMPLETED)
        self.assertIs(second.status, TaskStatus.COMPLETED)
        self.assertEqual(pipeline.run.call_count, 2)
