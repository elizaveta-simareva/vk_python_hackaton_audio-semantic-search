"""Unit tests for the asynchronous FIFO queue."""

import asyncio
import unittest

from core.models import Lecture, Task
from workers.task_queue import TaskQueue


TIMEOUT = 5.0


def make_task(number: int = 1) -> Task:
    return Task(
        task_id=f"task-{number}",
        lecture=Lecture(
            lecture_id=f"lecture-{number}",
            file_path=f"lecture-{number}.mp4",
        ),
    )


class TestTaskQueue(unittest.IsolatedAsyncioTestCase):
    async def test_empty_queue(self):
        queue = TaskQueue()
        self.assertTrue(queue.empty())
        self.assertEqual(queue.qsize(), 0)
        await asyncio.wait_for(queue.join(), TIMEOUT)

    async def test_put_get_preserves_task_and_updates_size(self):
        queue = TaskQueue()
        task = make_task()

        await queue.put(task)
        self.assertFalse(queue.empty())
        self.assertEqual(queue.qsize(), 1)

        self.assertIs(await asyncio.wait_for(queue.get(), TIMEOUT), task)
        self.assertTrue(queue.empty())
        self.assertEqual(queue.qsize(), 0)
        queue.task_done()
        await asyncio.wait_for(queue.join(), TIMEOUT)

    async def test_fifo_order(self):
        queue = TaskQueue()
        tasks = [make_task(number) for number in range(3)]

        for task in tasks:
            await queue.put(task)

        for expected in tasks:
            self.assertIs(await asyncio.wait_for(queue.get(), TIMEOUT), expected)
            queue.task_done()

        await asyncio.wait_for(queue.join(), TIMEOUT)
        self.assertTrue(queue.empty())

    async def test_get_waits_when_queue_is_empty(self):
        queue = TaskQueue()
        consumer = asyncio.create_task(queue.get())
        try:
            await asyncio.sleep(0)
            self.assertFalse(consumer.done())

            task = make_task()
            await queue.put(task)
            self.assertIs(await asyncio.wait_for(consumer, TIMEOUT), task)
            queue.task_done()
            await asyncio.wait_for(queue.join(), TIMEOUT)
        finally:
            if not consumer.done():
                consumer.cancel()
            await asyncio.gather(consumer, return_exceptions=True)

    async def test_put_waits_when_bounded_queue_is_full(self):
        queue = TaskQueue(maxsize=1)
        first, second = make_task(1), make_task(2)

        await queue.put(first)
        producer = asyncio.create_task(queue.put(second))
        try:
            await asyncio.sleep(0)
            self.assertFalse(producer.done())
            self.assertEqual(queue.qsize(), 1)

            self.assertIs(await asyncio.wait_for(queue.get(), TIMEOUT), first)
            queue.task_done()
            await asyncio.wait_for(producer, TIMEOUT)

            self.assertIs(await asyncio.wait_for(queue.get(), TIMEOUT), second)
            queue.task_done()
            await asyncio.wait_for(queue.join(), TIMEOUT)
        finally:
            if not producer.done():
                producer.cancel()
            await asyncio.gather(producer, return_exceptions=True)

    async def test_join_waits_for_processing_not_only_empty_queue(self):
        queue = TaskQueue()
        await queue.put(make_task())
        await queue.get()
        self.assertTrue(queue.empty())

        waiter = asyncio.create_task(queue.join())
        try:
            await asyncio.sleep(0)
            self.assertFalse(waiter.done())
            queue.task_done()
            await asyncio.wait_for(waiter, TIMEOUT)
        finally:
            if not waiter.done():
                waiter.cancel()
            await asyncio.gather(waiter, return_exceptions=True)

    async def test_extra_task_done_raises_value_error(self):
        queue = TaskQueue()
        await queue.put(make_task())
        await queue.get()
        queue.task_done()

        with self.assertRaises(ValueError):
            queue.task_done()
