"""Unit tests for Worker; no real ML models are loaded."""

import asyncio
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import AsyncMock, Mock, call, patch

from core.models import Lecture, PipelineContext, Task, TaskStatus
from core.pipeline import Pipeline
from workers.task_queue import TaskQueue
from workers.worker import Worker


TIMEOUT = 5.0


def make_task(number: int = 1) -> Task:
    return Task(
        task_id=f"task-{number}",
        lecture=Lecture(
            lecture_id=f"lecture-{number}",
            file_path=f"lecture-{number}.mp4",
        ),
    )


class TestWorker(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.queue = TaskQueue()
        self.pipeline = Mock(spec=Pipeline)
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.update_status = Mock()
        self.worker = Worker(
            queue=self.queue,
            pipeline=self.pipeline,
            executor=self.executor,
            update_status=self.update_status,
        )
        self.addCleanup(self.executor.shutdown, wait=True)

    async def test_execute_success_uses_separate_thread(self):
        task = make_task()
        event_loop_thread = threading.get_ident()
        observed_threads = []
        observed_contexts = []

        def process(context):
            observed_threads.append(threading.get_ident())
            observed_contexts.append(context)
            return context

        self.pipeline.run.side_effect = process

        await asyncio.wait_for(self.worker.execute(task), TIMEOUT)

        self.pipeline.run.assert_called_once()
        self.assertEqual(len(observed_threads), 1)
        self.assertNotEqual(observed_threads[0], event_loop_thread)
        self.assertIsInstance(observed_contexts[0], PipelineContext)
        self.assertIs(observed_contexts[0].lecture, task.lecture)
        self.assertEqual(
            self.update_status.call_args_list,
            [
                call(task.task_id, TaskStatus.PROCESSING, None),
                call(task.task_id, TaskStatus.COMPLETED, None),
            ],
        )

    async def test_execute_failure_sets_error_and_logs_traceback(self):
        task = make_task()
        self.pipeline.run.side_effect = ValueError("invalid recording")

        with self.assertLogs("workers.worker", level="ERROR") as logs:
            await asyncio.wait_for(self.worker.execute(task), TIMEOUT)

        self.assertEqual(
            self.update_status.call_args_list,
            [
                call(task.task_id, TaskStatus.PROCESSING, None),
                call(task.task_id, TaskStatus.FAILED, "invalid recording"),
            ],
        )
        self.assertTrue(any("invalid recording" in line for line in logs.output))
        self.assertTrue(any(record.exc_info for record in logs.records))

    async def test_run_continues_after_failed_task_and_marks_both_done(self):
        first, second = make_task(1), make_task(2)
        self.pipeline.run.side_effect = [ValueError("broken audio"), None]
        await self.queue.put(first)
        await self.queue.put(second)
        worker_task = asyncio.create_task(self.worker.run())

        try:
            with self.assertLogs("workers.worker", level="ERROR"):
                await asyncio.wait_for(self.queue.join(), TIMEOUT)

            self.assertEqual(self.pipeline.run.call_count, 2)
            self.assertEqual(
                self.update_status.call_args_list,
                [
                    call(first.task_id, TaskStatus.PROCESSING, None),
                    call(first.task_id, TaskStatus.FAILED, "broken audio"),
                    call(second.task_id, TaskStatus.PROCESSING, None),
                    call(second.task_id, TaskStatus.COMPLETED, None),
                ],
            )
            self.assertTrue(self.queue.empty())
            self.assertFalse(worker_task.done())
        finally:
            worker_task.cancel()
            await asyncio.gather(worker_task, return_exceptions=True)

    async def test_run_marks_queue_done_even_if_execute_raises(self):
        task = make_task()
        await self.queue.put(task)

        # An unexpected error outside Worker.execute's normal handler.
        failing_execute = AsyncMock(side_effect=RuntimeError("unexpected"))
        with patch.object(self.worker, "execute", failing_execute):
            with self.assertRaisesRegex(RuntimeError, "unexpected"):
                await asyncio.wait_for(self.worker.run(), TIMEOUT)

        failing_execute.assert_awaited_once_with(task)
        await asyncio.wait_for(self.queue.join(), TIMEOUT)

    async def test_idle_worker_can_be_cancelled(self):
        worker_task = asyncio.create_task(self.worker.run())
        try:
            await asyncio.sleep(0)
            self.assertFalse(worker_task.done())
        finally:
            worker_task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await worker_task

        # No phantom task_done() for a cancelled empty-queue get().
        await asyncio.wait_for(self.queue.join(), TIMEOUT)
        self.pipeline.run.assert_not_called()
        self.update_status.assert_not_called()
