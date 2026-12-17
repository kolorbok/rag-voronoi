# Current unified commands

The old Python-side batch embedding and `index-passages` handoff has been replaced by native C++ `--backend ollama` inside the same streaming pipeline. The Python CLI only invokes the C++ pipeline and handles text query/chat at inference time.

See `../UNIFIED_DEPLOY.md`.

```bash
python3 scripts/rag_ollama.py --exe ./build-ollama/rag_ingest build documents --clusters 8 --index rag-real.bin
python3 scripts/rag_ollama.py --exe ./build-ollama/rag_ingest ask 'my question' --index rag-real.bin --chat-model gemma3:1b
```

---

## Legacy script notes (may describe the previous build implementation)

# Скрипты RAG-проекта

Этот файл можно положить в `scripts/README.md`. Команды ниже запускаются из корня проекта, где лежит основной `README.md`.

| Файл | Назначение |
| --- | --- |
| `rag_ollama.py` | Загружает документы `.txt` и `.md` в UTF-8, получает эмбеддинги MiniLM через Ollama и вызывает `rag_ingest` для построения индекса и поиска. С параметром `--chat-model` передаёт найденные фрагменты модели для генерации ответа. |
| `rag_questions.py` | Открывает интерактивную строку `Вопрос:`. Каждый запрос передаётся в `rag_ollama.py` с моделью `gemma3:1b`. Для выхода используется `/exit`. |
| `benchmark.py` | Запускает C++-движок на синтетических данных с разным числом документов и потоков. Записывает метрики каждого запуска в CSV и выводит медианное время. Ollama для этого скрипта не нужна. |

## Запуск на Windows

Для текстового поиска нужны Python 3, собранный `rag_ingest.exe` и запущенная Ollama. Для генерации ответов через интерактивный скрипт установи обе модели, если их ещё нет.

```cmd
ollama pull all-minilm:l6-v2
```

```cmd
ollama pull gemma3:1b
```

Построй индекс на основном README проекта. Вместо `README.md` можно передать путь к другому файлу или к папке с документами. Индекс по умолчанию сохраняется как `rag-minilm.bin` в текущей папке. Если там уже есть файл с таким именем, скрипт откажется его перезаписывать.

```cmd
python scripts\rag_ollama.py build README.md
```

Задай один вопрос с генерацией ответа или запусти интерактивный ввод.

```cmd
python scripts\rag_ollama.py ask "Which optional index backend requires hnswlib?" --chat-model gemma3:1b
```

```cmd
python scripts\rag_questions.py
```

Без `--chat-model` команда `ask` выводит найденные фрагменты с оценками сходства. По умолчанию она выводит до пяти фрагментов и ищет по всем ячейкам индекса. Параметр `--top-k` меняет число фрагментов.

Для короткого замера на CPU выполни:

```cmd
python scripts\benchmark.py cmake-build-debug\rag_ingest.exe --backend cpu --sizes 100,1000 --threads 1,4 --repeat 3 --output benchmark.csv
```

В `--sizes` и `--threads` значения перечисляются через запятую. Для замеров CUDA укажи `--backend cuda` и путь к сборке с поддержкой CUDA.

## Какие пути менять на другом компьютере

Если проект переместился в другую папку, сохрани скрипты в `scripts` и запускай команды из нового корня. Абсолютный путь `D:\prog\rag_project` в коде скриптов не прописан.

| Что отличается | Что указать |
| --- | --- |
| Путь к Python | Используй `python` из PATH или замени первое слово команды полным путём к своему `python.exe` в кавычках. |
| Путь к сборке C++ | По умолчанию `rag_ollama.py` ищет `cmake-build-debug/rag_ingest.exe` относительно корня проекта. Для разового запуска поставь `--exe "путь к файлу"` **перед** `build` или `ask`. Для `benchmark.py` путь к программе указывается первым аргументом. |
| Путь к сборке при запуске `rag_questions.py` | Скрипт сам находит `rag_ollama.py` рядом с собой. Параметр `--exe` он не передаёт. Если сборка лежит в другом месте, измени `default=ROOT / "cmake-build-debug" / "rag_ingest.exe"` в строке `parser.add_argument("--exe", ...)` внутри `rag_ollama.py`. Например, для сборки в папке `build` укажи `default=ROOT / "build" / "rag_ingest.exe"`. |
| Путь к документам и индексу | Источник передаётся после `build`. Для другого индекса укажи один и тот же `--index "путь"` при `build` и `ask`. Интерактивный скрипт использует `rag-minilm.bin` из корня проекта. |
| Адрес Ollama | При обычном локальном запуске подходит `http://127.0.0.1:11434` на любом компьютере. Если локальный сервер слушает другой порт, измени `OLLAMA_URL` в `rag_ollama.py`. |

Пример для сборки в другой папке и своего набора документов:

```cmd
python scripts\rag_ollama.py --exe "build\rag_ingest.exe" build "documents" --index "documents.bin"
```

```cmd
python scripts\rag_ollama.py --exe "build\rag_ingest.exe" ask "What do the documents say?" --index "documents.bin" --chat-model gemma3:1b
```

На Linux или macOS в командах обычно используется `python3`, а C++-файл запуска передаётся без расширения `.exe`, например `--exe ./build/rag_ingest`. Для интерактивного режима в этом случае укажи `default=ROOT / "build" / "rag_ingest"`.
