# ДЗ 3 · Qwen3.5-0.8B и вызов инструментов

Копертехов Александр (без отчества), группа М05-602б.

[Условие и материалы МФТИ](https://github.com/Dustin-RS/LLM_MIPT/tree/mipt_26f/homeworks/hw03_lora_tools) · [Модель](https://huggingface.co/Qwen/Qwen3.5-0.8B) · [Исходный набор Salesforce xLAM, CC BY 4.0](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k)

**Итоговый адаптер E** дал 237/300 полных совпадений на dev (79,00%), в том числе 55/60 правильных отказов. Это LoRA с рангом 16 и alpha 32 на всех линейных слоях. Обучение за одну эпоху заняло 36,24 минуты на Tesla T4 при пиковом расходе 11,51 ГБ.

[Скачать адаптер E (ZIP, 38,2 МиБ)](https://github.com/AlexandrKopertehov/hw03_lora_tools/releases/download/v1/hw03_adapter.zip) · [Отчёт и разбор ошибок](report.md) · [Все семь запусков](experiments.csv) · [Открыть в Colab](https://colab.research.google.com/github/AlexandrKopertehov/hw03_lora_tools/blob/main/hw03_colab.ipynb)

| Модель | Точность на dev | Валидный формат на тесте | Файл предсказаний |
|---|---:|---:|---|
| Базовая, zero-shot | 25,67% | 435/500 (87,0%) | [test_answers_base.jsonl](test_answers_base.jsonl) |
| LoRA E | **79,00%** | **496/500 (99,2%)** | [test_answers.jsonl](test_answers.jsonl) |

Точность на тесте неизвестна. Доля ответов в допустимом формате показывает, сколько результатов удалось разобрать по правилам `score.py`.

Обучение и полная оценка dev выполнены на Tesla T4. Тестовые ответы получены на Apple M4 Pro. На выборке из 52 запросов dev исходный текст E совпал с T4 во всех случаях. В `test_answers.jsonl` все 500 ID, 496 допустимых ответов и 4 значения `null`. Повторная генерация на Mac воспроизвела 50 из 50 текстов, включая один невалидный. [Команды для независимой проверки](#независимая-проверка).

## Повторить генерацию с готовым адаптером

Проверенная среда — Google Colab, Tesla T4, Python 3.13, PyTorch 2.14.1+cu130. Для первого запуска клонируйте репозиторий. Если вы уже в корне проекта, начните с установки библиотек. Архив из [релиза v1](https://github.com/AlexandrKopertehov/hw03_lora_tools/releases/tag/v1) содержит `adapter_model.safetensors`, `adapter_config.json` и `run_config.json`. Базовая модель скачивается отдельно при первом запуске. Её ревизия зафиксирована в [src/common.py](src/common.py).

```bash
git clone https://github.com/AlexandrKopertehov/hw03_lora_tools.git
cd hw03_lora_tools
python -m pip install -r requirements.txt
python prepare_data.py
curl -fL https://github.com/AlexandrKopertehov/hw03_lora_tools/releases/download/v1/hw03_adapter.zip -o hw03_adapter.zip
echo "2138d31974a2e2bd66036c72a1ceae211319f12a752c5cdb56d6a82a31549387  hw03_adapter.zip" | sha256sum -c -
python -m zipfile -e hw03_adapter.zip adapter
python predict.py --adapter adapter --input data/test_inputs.jsonl --output runs/replay/test_answers.jsonl
python predict.py --adapter none --input data/test_inputs.jsonl --output runs/replay/test_answers_base.jsonl
```

Файлы в корне содержат исходные предсказания. Для повторного запуска выбран отдельный каталог. Путь к любому входному JSONL с полями `id`, `query` и `tools` можно передать через `--input`. Для уже подготовленного входного файла скачивать данные курса не требуется.

## Генерация на Mac с Apple Silicon

Для локальной генерации используется PyTorch с Metal (MPS). Скрипт вызывает ту же функцию `generate` из `predict.py`. Параметры декодирования, шаблон промпта и обработка ошибок JSON общие для Mac и T4. Из-за различий в вычислениях ответы на разных устройствах могут расходиться.

В отдельном окружении Python 3.12 установите библиотеки и распакуйте архив E. Скачайте его по ссылке в начале README в корень проекта и выполните команды из этого каталога.

```bash
python -m pip install torch==2.16.0 transformers==5.27.0 peft==0.22.0 accelerate==1.16.0
python prepare_data.py
echo "2138d31974a2e2bd66036c72a1ceae211319f12a752c5cdb56d6a82a31549387  hw03_adapter.zip" | shasum -a 256 -c -
python -m zipfile -e hw03_adapter.zip adapter
python scripts/generate_mac.py --adapter adapter --input data/test_inputs.jsonl --output runs/replay_mac/test_answers.jsonl
python scripts/generate_mac.py --adapter none --input data/test_inputs.jsonl --output runs/replay_mac/test_answers_base.jsonl
```

Скрипт загружает зафиксированную ревизию модели из Hugging Face. Для готовой локальной копии этой ревизии укажите каталог через `--base`. Рядом с результатом сохраняются исходные ответы и настройки. После прерывания повторите ту же команду, чтобы продолжить с последней полной группы из четырёх запросов. Для независимого прогона укажите другой путь вывода. Обучение и проверка на T4 используют исходные команды и `requirements.txt`.

## Обучить выбранный адаптер с нуля

После установки библиотек и `python prepare_data.py` выполните следующие команды на T4. Они используют только `data/train.jsonl` для обучения. Для этой проверки архив с весами не нужен.

```bash
python train.py --config E
python predict.py --adapter runs/E/adapter --input data/dev.jsonl --output runs/E/dev_answers.jsonl
python score.py --pred runs/E/dev_answers.jsonl --ref data/dev.jsonl --errors runs/E/errors.jsonl
python predict.py --adapter runs/E/adapter --input data/test_inputs.jsonl --output runs/retrained/test_answers.jsonl
```

## Все эксперименты в Google Colab

1. Открыть [Colab](https://colab.research.google.com/), выбрать «Файл → Загрузить блокнот» и загрузить **hw03_colab.ipynb**. Внутри уже есть исходники. Если в копии проекта нет блокнота, собрать его командой `python scripts/build_colab.py`. Данные и базовые веса скачиваются при запуске.
2. Выбрать «Среда выполнения → Сменить среду выполнения → T4 GPU». Выполнить все ячейки. По умолчанию выбран режим `main`. Для быстрой проверки выбрать `smoke` до запуска. Он проверит два шага обучения, сохранение, загрузку адаптера и генерацию для восьми запросов dev.
3. Для продолжения выбрать режим в первой ячейке и выполнить все ячейки снова. Режим `main` запускает обе базы и A–E. Для отдельных сессий удобен режим `custom` со списком, например `zero three A`, затем `B C`, затем `D E`. `tune` добавляет ещё пять сравнений. Запуски с сохранёнными результатами пропускаются.
4. После сравнения выбрать `final`. По умолчанию победитель определяется по точности на всех 300 примерах dev. Для воспроизведения выбора из отчёта задать `WINNER = "E"`. Архив содержит проект, адаптер и отдельную папку с диагностикой.

По умолчанию результаты хранятся в Google Drive в папке `MyDrive/hw03_lora_tools/runs_v2`. В `run.log` записывается ход выполнения. При первом запуске Colab предложит подключить Диск. Если выключить сохранение, файлы останутся только на временной машине. После разрыва сессии выбрать тот же каталог и запустить нужные этапы заново. Не запускать одновременно две сессии в одном каталоге.

Ноутбук распаковывает копию кода во временный каталог. Изменения в локальных файлах попадут в него после `python scripts/build_colab.py`. При изменении кода или гиперпараметров задайте новый каталог результатов.

## Все эксперименты из командной строки

Выполнять в свежей копии проекта. Команда `--final` обновляет оба файла ответов и CSV в корне. Скрипты запускаются в отдельных процессах.

```bash
python -m pip install -r requirements.txt
python prepare_data.py
python -m unittest discover -s tests -v
python run.py --stages zero three A B C D E
python run.py --final best
python scripts/audit.py --runs runs --submission .
```

Команда `python run.py` обновляет сводные таблицы. Короткая проверка доступна через `python run.py --stages smoke`. Варианты `E10 E30 E_lr E_short E_alpha` оставлены для дополнительных исследований и в отчёт не входят.

Вместо пути можно передать ID репозитория адаптера на Hugging Face Hub. Для QLoRA обязательно сохранить вместе с весами файл `run_config.json`. Для базового 3-shot добавить `--shots 3`. Примеры фиксированы в `src/common.py` и взяты из train. Сценарий zero-shot и загрузка адаптера не требуют train при наличии входного файла.

## Матрица экспериментов

| Запуск | Метод | r | alpha | Модули | Доля отрицательных |
|---|---|---:|---:|---|---:|
| A | LoRA | 8 | 16 | attention | 0% |
| B | LoRA | 16 | 32 | attention | 0% |
| C | LoRA | 16 | 32 | all-linear | 0% |
| D | QLoRA NF4 | 16 | 32 | all-linear | 0% |
| E | LoRA | 16 | 32 | all-linear | 20% |

В attention входят обычное внимание и проекции Gated DeltaNet. All-linear дополнительно покрывает MLP. A–D используют одну эпоху, 5000 примеров и 313 запланированных обновлений. В E 6250 примеров и 391 обновление. E_short ограничивает E до 313 шагов. E10 и E30 меняют долю отрицательных примеров до 10% и 30%, E_lr снижает learning rate до 1e-4, E_alpha снижает alpha до 16.

Для создания отрицательных примеров используются только строки train. Убираются все запрошенные инструменты и сохраняется хотя бы один посторонний. Для 10% и 20% хватает строк с одним вызовом. Для 30% добавляются и строки с несколькими вызовами. Исходные строки остаются в обучении. При сравнении долей учитывать эту разницу и число шагов.

Настройки в `configs/experiments.json`. Seed 42, AdamW, learning rate 2e-4, cosine, warmup 3%, dropout 0.05, микробатч 2, накопление 8, FP16 autocast с начальным масштабом GradScaler 32. Обучаются только LoRA-параметры. Для формирования JSON используется текстовый шаблон Qwen с отключённым thinking. В промпте показан JSON-массив для одного вызова, после запроса повторяется требование квадратных скобок. Лимит генерации 384 токена. При ошибке JSON в calls записывается null, при отсутствии инструмента ожидается [].

## Проверки и диагностические файлы

- `prepare_data.py` проверяет SHA-256 трёх файлов среза курса. Оригинальный `score.py` считает полное совпадение. Доля правильных имён, корректность формата и разбиение по наличию инструмента доступны в `runs/details.csv`.
- `runs/<имя>/training.json` содержит версии, GPU, число параметров, время цикла обучения с сохранением промежуточного состояния, пиковую выделенную память CUDA в десятичных ГБ и число пропущенных обновлений. Для базовых моделей обучение отсутствует. Время генерации с загрузкой модели хранится в `inference.json`.
- Состояние адаптера, оптимизатора, планировщика, GradScaler и генераторов случайных чисел сохраняется каждые 75 шагов в `resume.pt`. После успешного завершения остаётся адаптер. При первом запуске возможна задержка на компиляцию ядер.
- В `runs/<имя>/` доступны `errors.jsonl`, `raw.jsonl` и `metrics.json`. В отчёте разобраны пять ошибок E.
- `--final best` проверяет все 500 ID, долю корректных ответов итоговой модели ≥95% и совпадение ≥90% на повторном запуске для 50 тестовых строк. Эталоны теста закрыты. Этот замер не гарантирует оценку на сервере.

## Независимая проверка

Для проверки совпадений с файлом сдачи достаточно распакованного адаптера и входов теста. Следующие команды создают выборку из 50 запросов с seed 42, заново запускают модель на T4 и сравнивают нормализованные вызовы по ID. На Mac во второй команде замените `predict.py` на `scripts/generate_mac.py`. При повторении эксперимента используйте уже созданную выборку.

```bash
python scripts/check_replay.py --make-sample runs/replay/inputs50.jsonl
python predict.py --adapter adapter --input runs/replay/inputs50.jsonl --output runs/replay/answers50.jsonl
python scripts/check_replay.py --replay runs/replay/answers50.jsonl
```

Из корня проекта `python scripts/audit.py --runs runs` повторно считает метрики всех строк `experiments.csv` по исходным предсказаниям. После `python run.py --final best` команда `python scripts/audit.py --runs runs --submission .` дополнительно проверяет тестовые файлы, повторные предсказания и комплект адаптера. Для проверки требуется папка локальных результатов, публиковать её не нужно.
