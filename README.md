# Поиск по видеолекциям

Сервис семантического поиска по лекциям: загружаешь аудио/видео → сервис
транскрибирует его с таймкодами, режет на смысловые фрагменты и по вопросу
возвращает релевантные цитаты с точным временем начала и конца.

## Что умеет

- загрузка видео/аудио (`.mp4 .mkv .webm .mov .avi .mp3 .wav .m4a .ogg .flac`);
- расшифровка речи через `faster-whisper` с таймкодами;
- смысловые чанки и гибридный поиск: BM25 + векторный (E5) + реранжирование;
- REST API с очередью задач и стримингом статуса (SSE);
- простой веб-интерфейс на том же сервере.

## Запуск

### 1. Клонировать и поставить зависимости

```powershell
git clone <repo-url>
cd vk_python_hackaton_audio-semantic-search
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

На Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Требуется Python 3.11+.

### 2. Запустить сервер

```powershell
uvicorn main:app --host 127.0.0.1 --port 8000
```

Открыть:

- веб-интерфейс — http://127.0.0.1:8000/
- Swagger/OpenAPI — http://127.0.0.1:8000/docs

При первом запуске сервер скачает Whisper `small`, а при индексации
первой непустой расшифровки загрузит E5. Для этого нужен доступ к интернету.

### Демо-режим без Whisper

Если нужно быстро посмотреть интерфейс и поиск, без реальной расшифровки:

```powershell
python run_dev.py
```

Этот лаунчер использует настоящий `SearchEngine` (только BM25) и заглушку
`DevTaskManager`: задача сама проходит `pending → processing → completed`,
а в индекс кладутся демо-цитаты (про GIL, asyncio и т.п.). Интерфейс —
http://127.0.0.1:8000/.

## Переменные окружения

| Переменная | По умолчанию | Назначение |
|---|---|---|
| `LECTURE_SEARCH_SEMANTIC` | `1` | `1` включает E5 и BM25, `0` оставляет только BM25 |
| `LECTURE_SEARCH_WHISPER_MODEL` | `small` | Размер модели Whisper (`tiny`/`base`/`small`/...) |
| `LECTURE_SEARCH_WORKERS` | `1` | Число воркеров обработки |

Если в окружении остались старые настройки, их можно явно переопределить перед запуском.

```powershell
$env:LECTURE_SEARCH_SEMANTIC = "1"
$env:LECTURE_SEARCH_WHISPER_MODEL = "small"
uvicorn main:app --host 127.0.0.1 --port 8000
```

### Про модели

- **Whisper** по умолчанию использует `small`. Для более быстрого запуска на слабом CPU можно выбрать `base`.
- **E5 (векторный поиск)** — `intfloat/multilingual-e5-small` (~135 МБ),
  кладётся в `.models/multilingual-e5-small/` (или путь задаётся
  `LECTURE_SEARCH_MODEL_DIR`). Если веса недоступны, поиск автоматически
  откатывается на BM25 — сервис продолжает работать.

## Как пользоваться

1. Открыть http://127.0.0.1:8000/.
2. Загрузить файл лекции — сервер вернёт `task_id` и `lecture_id`.
3. Дождаться статуса «Готово» (обновляется через SSE).
4. Ввести вопрос (например, «где объясняли про GIL?») — получить цитаты с таймкодами.

API подробно описан в [api/README.md](api/README.md).

## Тесты

```powershell
pytest -q
```

Тесты не требуют скачивания моделей: `WhisperModel` и `Embedder` замоканы,
а тесты настоящей модели E5 пропускаются, если локальных весов нет.

## Структура проекта

```
api/             REST API, схемы, загрузка файлов, веб-интерфейс
workers/         очередь задач, TaskManager, Worker
core/            общие модели, Pipeline, логирование, исключения
transcription/   расшифровка (faster-whisper) и нарезка на чанки
search/          эмбеддинги, векторный и BM25-поиск, реранжирование
tests/           тесты модулей и интеграционный тест
main.py          точка входа: сборка API + пайплайн + очередь
run_dev.py       dev-лаунчер на демо-заглушке
```

## Возможные проблемы

- `open() got an unexpected keyword argument 'metadata_errors'` — несовместимость
  `PyAV` и `faster-whisper`; в `requirements.txt` версия зафиксирована (`av>=11,<19`).
  Обнови зависимости: `pip install -r requirements.txt`.
- При первой обработке файла сервер распознаёт речь и загружает E5.
- Если поиск работает только по словам, проверь значение `LECTURE_SEARCH_SEMANTIC`
  и предупреждения о загрузке E5 в журнале. После исправления перезапусти
  `uvicorn main:app` и загрузи лекцию заново.
- Загруженные файлы лежат в `uploads/` (в `.gitignore`).
