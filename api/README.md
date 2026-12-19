# API — REST-слой сервиса поиска по лекциям

Владелец пакета: **Участник 1**. Код — в `api/`.

Слой принимает файл лекции, ставит задачу в очередь, отдаёт статус (опросом и
через SSE), проксирует поиск в `SearchEngine` и возвращает цитаты с таймкодами.
Бизнес-логики распознавания/поиска здесь нет — всё делегируется `TaskManager`
(Участник 2) и `SearchEngine` (Участник 5).

## Быстрый старт (dev, без остальных участников)

```powershell
pip install -r requirements.txt
python run_dev.py       # Swagger: http://127.0.0.1:8000/docs
pytest -q
```

`run_dev.py` поднимает приложение на реальном `SearchEngine` (`search/`, по умолчанию
только BM25 — без скачивания модели) и `DevTaskManager` из `api/dev_stubs.py`: задача
сама проходит `pending → processing → completed` и индексирует демо-чанки.
В сборке `main.py` (Участник 3) передаёт реальные объекты в `create_app(...)`.

## Веб-интерфейс

Одна страница в `api/static/` (`index.html`, `app.js`, `style.css`), отдаётся тем же
FastAPI по адресу `/` (монтируется в `create_app` автоматически, если папка есть).
Позволяет: загрузить файл, следить за статусом через SSE и искать цитаты с таймкодами.

Запуск: `python run_dev.py`, затем открыть `http://127.0.0.1:8000/`.
Можно отключить/заменить папку параметром `ui_dir`.

## Базовый URL

Все эндпоинты — под префиксом `/api`.
Форматы: JSON (везде, кроме загрузки файла и SSE), `multipart/form-data` (загрузка),
`text/event-stream` (стрим статуса).

## Эндпоинты

| Метод | Путь | Назначение |
|---|---|---|
| POST | `/api/lectures` | Загрузить файл лекции и поставить задачу |
| GET | `/api/tasks/{task_id}` | Текущий статус задачи |
| GET | `/api/tasks/{task_id}/stream` | SSE-стрим статуса до завершения |
| POST | `/api/search` | Поиск цитат по лекции |
| GET | `/api/health` | Проверка живости сервиса |

### POST /api/lectures

Загрузка файла.

- `Content-Type: multipart/form-data`
- поле: `file` (обязательно)

Ответ `202 Accepted`:

```json
{
  "task_id": "task-1a2b3c4d5e6f",
  "lecture_id": "9f1c2e7a4b8d4c33a1f0e2d3c4b5a697",
  "status": "pending",
  "error": null
}
```

`lecture_id` генерирует API (uuid hex), `task_id` — `TaskManager`.
Файл сохраняется как `uploads/{lecture_id}{ext}`.

Ошибки: `415` — неподдерживаемый формат, `413` — файл больше лимита,
`422` — не передан файл.

### GET /api/tasks/{task_id}

Ответ `200`:

```json
{
  "task_id": "task-1a2b3c4d5e6f",
  "status": "processing",
  "error": null
}
```

`status` — одно из `pending | processing | completed | failed`.
При `failed` в `error` приходит текст ошибки из `Task.error`.

Ошибки: `404` — задача не найдена.

### GET /api/tasks/{task_id}/stream

Server-Sent Events. Значение статуса опрашивается каждые 0.5 с и отправляется
событием `data:` в JSON:

```
data: {"task_id":"task-1a2b3c4d5e6f","status":"pending"}

data: {"task_id":"task-1a2b3c4d5e6f","status":"processing"}

data: {"task_id":"task-1a2b3c4d5e6f","status":"failed","error":"..."}
```

- Поток закрывается после события с `completed` или `failed`.
- Поле `error` присутствует только при ошибке.
- `404` — задача не найдена (обычный JSON-ответ, не SSE).
- `Content-Type: text/event-stream`.

### POST /api/search

Запрос:

```json
{
  "lecture_id": "9f1c2e7a4b8d4c33a1f0e2d3c4b5a697",
  "query": "где препод объяснял про GIL?",
  "top_k": 3
}
```

`top_k` необязателен, по умолчанию `3`, допустимо `1..20`.

Ответ `200`:

```json
{
  "lecture_id": "9f1c2e7a4b8d4c33a1f0e2d3c4b5a697",
  "query": "где препод объяснял про GIL?",
  "results": [
    {
      "text": "GIL — это глобальная блокировка интерпретатора...",
      "start": 12.0,
      "end": 16.5,
      "score": 0.95
    }
  ]
}
```

`start`/`end` — **float, секунды** (форматирует фронт).
`score` — необязательное поле.

Ошибки: `404` — индекс лекции не найден (не проиндексирована), `422` — ошибка
валидации (пустой `query`, отсутствует `lecture_id`, `top_k` вне диапазона).

### GET /api/health

```json
{"status": "ok"}
```

## Формат ошибок

Стандартный формат FastAPI: `{"detail": "..."}`.
Для `422` `detail` — список ошибок валидации Pydantic.

## Контракт с другими модулями

Пакет `api` не импортирует `workers/` и `search/` напрямую — только протоколы из
`api/interfaces.py`.

### TaskManager (Участник 2)

```python
class TaskManagerLike(Protocol):
    async def start(self) -> None: ...
    async def stop(self) -> None: ...
    async def submit(self, lecture: Lecture) -> Task: ...
    def get_status(self, task_id: str) -> TaskStatus: ...   # KeyError, если задачи нет
    def get_task(self, task_id: str) -> Task | None: ...
    def update_status(self, task_id: str, status: TaskStatus) -> None: ...
```

- `submit()` возвращает `Task` (в нём `task_id` и `lecture.lecture_id`).
- `get_status()` возвращает `TaskStatus`; неизвестный `task_id` → `KeyError`.
- **`get_task()` нужен, чтобы отдать `Task.error`** в статусе и SSE. API вызывает
  его безопасно: если метода нет, `error` будет `null`.
- `error` — поле `Task` (`str | None`), заполняет `TaskManager`/воркер.

### SearchEngine (Участник 5)

```python
class SearchEngineLike(Protocol):
    def search(self, lecture_id: str, query: str, top_k: int = 3) -> list[SearchResult]: ...
```

При отсутствии индекса — `IndexNotFoundError` (из `api.interfaces`) либо `KeyError`;
API преобразует это в `404`.

## Сборка в main.py (Участник 3)

```python
from contextlib import asynccontextmanager

from api.app import create_app
from workers.task_manager import TaskManager
from search.search_engine import SearchEngine

task_manager = TaskManager()
engine = SearchEngine()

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
    upload_dir="uploads",
    max_upload_bytes=500 * 1024 * 1024,
    cors_origins=["http://localhost:5173"],
    lifespan=lifespan,
)
```

`create_app` кладёт `task_manager`, `search_engine`, `file_manager` в `app.state`.
README участника 3 дополнит пайплайн (`Transcriber → TextChunker → IndexBuilder`).

## Параметры create_app

| Параметр | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `task_manager` | `TaskManagerLike` | — | Реальный менеджер задач |
| `search_engine` | `SearchEngineLike` | — | Реальный поисковый движок |
| `upload_dir` | `str \| Path` | `"uploads"` | Куда сохранять файлы |
| `max_upload_bytes` | `int \| None` | 500 МБ | Лимит размера файла |
| `cors_origins` | `list[str] \| None` | `None` | Домены UI для CORS |
| `lifespan` | `callable \| None` | `None` | `start()/stop()` TaskManager и т.п. |
| `ui_dir` | `str \| Path \| None` | `api/static` | Папка веб-интерфейса; монтируется на `/` |

## Файлы

Допустимые расширения: `.mp4 .mkv .webm .mov .avi .mp3 .wav .m4a .ogg .flac`.
Проверяется расширение; лимит размера — `max_upload_bytes` (по умолчанию 500 МБ).
Имя файла — `{lecture_id}{ext}`, пользовательское имя не используется.

## Что ещё не зафиксировано

- `404` или `409` при поиске по ещё не проиндексированной лекции (сейчас `404`).
- Нужен ли endpoint удаления лекции/файла.
- Домены UI для CORS и владелец UI/Telegram-бота.
