from dataclasses import dataclass, field
from enum import Enum


class TaskStatus(Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Lecture:
    lecture_id: str
    file_path: str


@dataclass
class Segment:
    text: str
    start: float
    end: float


@dataclass
class Chunk:
    text: str
    start: float
    end: float


@dataclass
class SearchResult:
    chunk: Chunk
    score: float


@dataclass
class Task:
    task_id: str
    lecture: Lecture
    status: TaskStatus = TaskStatus.PENDING
    error: str | None = None


@dataclass
class PipelineContext:
    lecture: Lecture
    segments: list[Segment] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)