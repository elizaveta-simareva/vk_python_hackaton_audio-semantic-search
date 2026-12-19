import logging

from core.base import PipelineStep
from core.exceptions import PipelineError
from core.models import PipelineContext


logger = logging.getLogger(__name__)


class Pipeline:
    """Последовательно запускает этапы обработки лекции."""

    def __init__(self) -> None:
        self.steps: list[PipelineStep] = []

    def add_step(self, step: PipelineStep) -> None:
        self.steps.append(step)

    def run(self, context: PipelineContext) -> PipelineContext:
        for step in self.steps:
            step_name = type(step).__name__
            logger.debug(
                "Запуск этапа %s для лекции %s", step_name, context.lecture.lecture_id
            )
            try:
                context = step.process(context)
            except Exception as exc:
                logger.exception(
                    "Ошибка этапа %s для лекции %s", step_name, context.lecture.lecture_id
                )
                raise PipelineError(f"Ошибка этапа {step_name}: {exc}") from exc
        return context
