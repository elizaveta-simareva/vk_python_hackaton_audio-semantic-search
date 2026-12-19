from faster_whisper import WhisperModel
from core.base import PipelineStep
from core.models import PipelineContext, Segment


class Transcriber(PipelineStep):
    def __init__(
            self,
            model_size: str = "small",
            device: str = "cpu"
    ):
        self.model = WhisperModel(
            model_size,
            device=device,
            compute_type="int8"
        )

    def transcribe(self, file_path: str) -> list[Segment]:
        segments, _ = self.model.transcribe(
            file_path,
            language=None
        )

        result = []

        for segment in segments:
            text = segment.text.strip()

            if text:
                result.append(
                    Segment(
                        text=text,
                        start=segment.start,
                        end=segment.end
                    )
                )

        return result

    def process(
            self,
            context: PipelineContext
    ) -> PipelineContext:

        context.segments = self.transcribe(
            context.lecture.file_path
        )

        return context


    