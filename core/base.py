from abc import ABC, abstractmethod

from core.models import PipelineContext


class PipelineStep(ABC):
    """Общий интерфейс синхронного этапа обработки лекции."""

    @abstractmethod
    def process(self, context: PipelineContext) -> PipelineContext:
        """Обработать контекст и передать его следующему этапу."""
        raise NotImplementedError("Этап должен реализовать метод process")
