import asyncio

from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

from core.models import Lecture, Task, TaskStatus
from core.pipeline import Pipeline
from workers.task_queue import TaskQueue
from workers.worker import Worker


class TaskManager:
    def __init__(
        self,
        pipeline: Pipeline,
        num_workers: int = 1,
        maxsize: int = 0,
    ) -> None:
        if num_workers <= 0:
            raise ValueError("Incorrect number of workers")
        self._pipeline: Pipeline = pipeline
        self._num_workers = num_workers
        self._queue = TaskQueue(maxsize=maxsize)
        self._tasks: dict[str, Task] = {}
        self._worker_tasks: list[asyncio.Task[None]] = []
        self._executor: ThreadPoolExecutor | None = None
        self._running: bool = False
        self._lock = asyncio.Lock()


    async def start(self) -> None:
        async with self._lock:
            if self._running:
                return

            self._executor = ThreadPoolExecutor(max_workers=self._num_workers)

            for _ in range(self._num_workers):
                worker = Worker(
                    queue=self._queue,
                    pipeline=self._pipeline,
                    executor=self._executor,
                    update_status=self.update_status
                )
                worker_task = asyncio.create_task(worker.run())
                self._worker_tasks.append(worker_task)

            self._running = True

    async def stop(self) -> None:
        async with self._lock:
            if not self._running:
                return

            self._running = False

            await self._queue.join()

            for task in self._worker_tasks:
                task.cancel()

            await asyncio.gather(
                *self._worker_tasks,
                return_exceptions=True,
            )

            if self._executor is not None:
                self._executor.shutdown(wait=True)
                self._executor = None

            self._worker_tasks.clear()


    async def submit(self, lecture: Lecture) -> Task:
        async with self._lock:
            if not self._running:
                raise RuntimeError("TaskManager is not running")

            task_id = str(uuid4())
            task = Task(
                task_id=task_id,
                lecture=lecture,
            )
            self._tasks[task_id] = task

            try:
                await self._queue.put(task)
            except asyncio.CancelledError:
                self._tasks.pop(task_id, None)
                raise

            return task

    def get_status(self, task_id: str) -> TaskStatus:
        return self._tasks[task_id].status

    def get_task(self, task_id: str) -> Task | None:
        return self._tasks.get(task_id)

    def update_status(
        self,
        task_id: str,
        status: TaskStatus,
        error: str | None = None,
    ) -> None:
        self._tasks[task_id].status = status
        self._tasks[task_id].error = error
