import logging
import unittest
from unittest.mock import patch

from core.base import PipelineStep
from core.exceptions import PipelineError
from core.logger import setup_logging
from core.models import Chunk, Lecture, PipelineContext, Segment, Task, TaskStatus
from core.pipeline import Pipeline


class CoreModelsTests(unittest.TestCase):
    def setUp(self):
        self.lecture = Lecture(lecture_id="lecture-1", file_path="uploads/lecture-1.mp4")

    def test_task_defaults_match_contract(self):
        task = Task(task_id="task-1", lecture=self.lecture)

        self.assertEqual(task.status, TaskStatus.PENDING)
        self.assertIsNone(task.error)

    def test_context_lists_are_independent(self):
        first = PipelineContext(lecture=self.lecture)
        second = PipelineContext(lecture=self.lecture)

        first.segments.append(Segment(text="first", start=1.0, end=2.0))
        first.chunks.append(Chunk(text="first", start=1.0, end=2.0))
        self.assertEqual(second.segments, [])
        self.assertEqual(second.chunks, [])


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.context = PipelineContext(
            lecture=Lecture(lecture_id="lecture-1", file_path="lecture.mp4")
        )

    def test_pipeline_step_is_abstract(self):
        with self.assertRaises(TypeError):
            PipelineStep()

    def test_empty_pipeline_returns_original_context(self):
        self.assertIs(Pipeline().run(self.context), self.context)

    def test_steps_run_in_order_and_pass_returned_context(self):
        calls = []
        replacement = PipelineContext(lecture=self.context.lecture)

        class FirstStep(PipelineStep):
            def process(self, context):
                calls.append(("first", context))
                return replacement

        class SecondStep(PipelineStep):
            def process(self, context):
                calls.append(("second", context))
                return context

        pipeline = Pipeline()
        pipeline.add_step(FirstStep())
        pipeline.add_step(SecondStep())

        self.assertIs(pipeline.run(self.context), replacement)
        self.assertEqual(calls, [("first", self.context), ("second", replacement)])

    def test_failure_stops_pipeline_and_preserves_original_exception(self):
        original = ValueError("ошибка распознавания")
        calls = []

        class FailingStep(PipelineStep):
            def process(self, context):
                raise original

        class NextStep(PipelineStep):
            def process(self, context):
                calls.append("next")
                return context

        pipeline = Pipeline()
        pipeline.add_step(FailingStep())
        pipeline.add_step(NextStep())

        with self.assertLogs("core.pipeline", level="ERROR") as logs:
            with self.assertRaises(PipelineError) as raised:
                pipeline.run(self.context)

        self.assertIs(raised.exception.__cause__, original)
        self.assertIn("FailingStep", str(raised.exception))
        self.assertIn("ошибка распознавания", str(raised.exception))
        self.assertIn("lecture-1", logs.output[0])
        self.assertEqual(calls, [])


class LoggingTests(unittest.TestCase):
    def test_logging_configuration(self):
        with patch("core.logger.logging.basicConfig") as configure:
            setup_logging(logging.DEBUG)

        configure.assert_called_once_with(
            level=logging.DEBUG,
            format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        )


if __name__ == "__main__":
    unittest.main()
