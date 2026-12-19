# Поиск по лекции

Модуль получает готовые `Chunk(text, start, end)` от `TextChunker`. Время в секундах. На выходе — исходные цитаты, отсортированные по релевантности.

## Запуск из корня проекта

```bash
python -m pip install -r requirements.txt
python -c "from search.embedder import Embedder; print(Embedder().encode_query('проверка').shape)"
python -m unittest discover -s tests -p "test_search*.py"
```

Вторая команда загружает [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small/tree/main/onnx) для CPU и печатает `(384,)`. Веса и токенизатор занимают около 135 МБ. Они сохраняются в `.models/multilingual-e5-small/onnx/`. Для другого расположения укажите в `LECTURE_SEARCH_MODEL_DIR` путь к каталогу, внутри которого лежит `onnx/`.

Скачивание происходит один раз. Тексты обрабатываются локально. Если загрузить модель не получилось, в журнале появится предупреждение и для этой лекции будет работать BM25. После восстановления модели повторите индексацию. При запуске тестов без весов две проверки E5 пропускаются.

## Подключение

```python
from core.models import Chunk, Lecture, PipelineContext
from core.pipeline import Pipeline
from search import IndexBuilder, SearchEngine

engine = SearchEngine()
pipeline = Pipeline()
# В приложении IndexBuilder идёт после Transcriber и TextChunker.
pipeline.add_step(IndexBuilder(engine))

context = PipelineContext(
    lecture=Lecture("lesson-1", "lesson.mp4"),
    chunks=[
        Chunk("Цикл while выполняется, пока условие истинно.", 12.5, 17.0),
        Chunk("Словарь хранит пары ключ и значение.", 30.0, 34.0),
    ],
)
pipeline.run(context)

for hit in engine.search("lesson-1", "Как повторять действие?", top_k=1):
    print(hit.chunk.start, hit.chunk.end, hit.chunk.text, hit.score)
```

В `create_app(search_engine=engine, ...)` передайте тот же объект. Индексы живут в памяти одного процесса. При повторной индексации старая версия доступна до публикации новой. В асинхронном обработчике используйте `await asyncio.to_thread(engine.search, lecture_id, query, top_k)`.

- Отсутствующий индекс вызывает `IndexNotFoundError`, наследника `KeyError`. API может вернуть 404. Готовая лекция без текста даёт пустой список.
- По умолчанию выдаются три цитаты. Внутренний метод принимает любой положительный целый `top_k` и непустой запрос. Валидация границ HTTP-запроса остаётся в API.
- BM25 ищет слова, а E5 и косинусное сходство находят близкие по смыслу фрагменты. Длинные тексты проходят через несколько окон модели.
- К вектору фрагмента добавляем по 15% от векторов соседей, если пауза не превышает 5 секунд. Текст и время цитаты сохраняются.
- Взвешенный RRF складывает `1 / (10 + позиция E5)` и `0.5 / (10 + позиция BM25)`. Позиции начинаются с единицы. Если цитаты в списке нет, его вклад равен нулю. Точная фраза даёт бонус 10%. При перекрытии от 70% длительности более короткой цитаты остаётся лучший результат. `score` задаёт порядок выдачи, трактовать его как процент уверенности нельзя.
- Для каждой лекции кэшируем последние 128 сочетаний запроса и `top_k`. Повторная индексация сбрасывает кэш этой лекции.
