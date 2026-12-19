import re

from core.base import PipelineStep
from core.models import Chunk, Segment, PipelineContext


class TextChunker(PipelineStep):
    def __init__(
            self,
            min_duration: float = 20.0,
            max_duration: float = 40.0,
            max_pause: float = 2.0,
            overlap: float = 5.0
    ):
        self.max_duration = max_duration  # максимальная продолжительность чанка
        self.min_duration = min_duration  # минимальная продолжительность чанка
        self.max_pause = max_pause  # максимальная пауза между соседними сегментами
        self.overlap = overlap

    @staticmethod
    def clean_text(text: str) -> str:  # метод очистки текста
        return re.sub(r"\s+", " ", text).strip()

    def create_chunk(self, segments: list[Segment]) -> Chunk:
        return Chunk(
            text=" ".join(
                self.clean_text(segment.text)
                for segment in segments
            ),
            start=segments[0].start,
            end=segments[-1].end
        )

    # метод объединения сегментов
    def split(self, segments: list[Segment]) -> list[Chunk]:
        chunks: list[Chunk] = []
        current: list[Segment] = []

        for segment in segments:
            if not self.clean_text(segment.text):
                continue

            if current:
                start = current[0].start
                end = current[-1].end

                duration = end - start
                new_duration = segment.end - start
                pause = segment.start - end

                if (
                    new_duration > self.max_duration
                    or (
                        duration >= self.min_duration
                        and pause > self.max_pause
                    )
                ):
                    chunks.append(self.create_chunk(current))

                    if pause > self.max_pause:
                        current = []
                    else:
                        overlap_start = end - self.overlap

                        current = [
                            item for item in current
                            if item.end > overlap_start
                            and segment.end - item.start <= self.max_duration
                        ]

            current.append(segment)

        if current:
            chunks.append(self.create_chunk(current))

        return chunks
    

    def process(
            self,
            context: PipelineContext
    ) -> PipelineContext:
        context.chunks = self.split(context.segments)

        return context

