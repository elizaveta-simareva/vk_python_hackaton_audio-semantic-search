from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .file_manager import FileManager
from .interfaces import SearchEngineLike, TaskManagerLike
from .routes import router


def create_app(
    *,
    task_manager: TaskManagerLike,
    search_engine: SearchEngineLike,
    upload_dir: str | Path = "uploads",
    max_upload_bytes: int | None = None,
    cors_origins: list[str] | None = None,
    lifespan=None,
    ui_dir: str | Path | None = None,
) -> FastAPI:
    app = FastAPI(title="Lecture Search API", version="0.1.0", lifespan=lifespan)

    app.state.task_manager = task_manager
    app.state.search_engine = search_engine
    app.state.file_manager = (
        FileManager(upload_dir)
        if max_upload_bytes is None
        else FileManager(upload_dir, max_bytes=max_upload_bytes)
    )

    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cors_origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    app.include_router(router)

    @app.get("/api/health")
    async def health() -> dict:
        return {"status": "ok"}

    # Веб-интерфейс (одна страница + статика). Монтируем последним, чтобы
    # маршруты /api/* имели приоритет. Если папки нет — просто пропускаем.
    if ui_dir is None:
        ui_dir = Path(__file__).parent / "static"
    ui_dir = Path(ui_dir)
    if ui_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(ui_dir), html=True), name="ui")

    return app
