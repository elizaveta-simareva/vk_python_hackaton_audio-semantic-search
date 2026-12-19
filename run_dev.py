"""Dev-лаунчер (не main.py).

Использует реальный SearchEngine (по умолчанию только BM25, без модели) и
DevTaskManager, который после "обработки" индексирует демо-чанки.

Запуск из корня репозитория:
    pip install -r requirements.txt
    python run_dev.py
    # UI:      http://127.0.0.1:8000/
    # Swagger: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

from contextlib import asynccontextmanager

import uvicorn

from api.app import create_app
from api.dev_stubs import DevTaskManager
from search import SearchEngine


def main() -> None:
    # semantic=False -> только BM25, без скачивания модели (135 МБ).
    # Для гибридного поиска: SearchEngine(semantic=True) + веса в .models/.
    engine = SearchEngine(semantic=False)
    task_manager = DevTaskManager(engine)

    @asynccontextmanager
    async def lifespan(app):
        await task_manager.start()
        try:
            yield
        finally:
            await task_manager.stop()

    app = create_app(
        task_manager=task_manager,
        search_engine=engine,
        lifespan=lifespan,
    )
    uvicorn.run(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
