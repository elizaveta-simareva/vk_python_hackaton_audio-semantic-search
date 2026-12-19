import asyncio
import logging

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from core.models import Task, TaskStatus, PipelineContext
from core.pipeline import Pipeline
from workers.task_queue import TaskQueue


StatusCallback = Callable[[str, TaskStatus, str | None], None]

logger = logging.getLogger(__name__)


class Worker:
    def __init__(
        self,
        queue: TaskQueue,
        pipeline: Pipeline,
        executor: ThreadPoolExecutor,
        update_status: StatusCallback,
    ) -> None:
        self._queue = queue
        self._pipeline = pipeline
        self._executor = executor
        self._update_status = update_status


    async def run(self) -> None:
        while True:
            task = await self._queue.get()

            try:
                await self.execute(task)
            finally:
                self._queue.task_done()

    async def execute(self, task: Task) -> None:
        self._update_status(
            task.task_id,
            TaskStatus.PROCESSING,
            None
        )
        try:
            context = PipelineContext(lecture=task.lecture)
            loop = asyncio.get_running_loop()

            await loop.run_in_executor(
                self._executor,
                self._pipeline.run,
                context,
            )
        except Exception as error:
            self._update_status(
                task.task_id,
                TaskStatus.FAILED,
                str(error)
            )
            logger.exception("Task %s failed", task.task_id)
        else:
            self._update_status(
                task.task_id,
                TaskStatus.COMPLETED,
                None
            )
