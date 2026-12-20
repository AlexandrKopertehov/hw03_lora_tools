"""Rebuild the standalone Colab and the uploadable source bundle, using stdlib."""

import base64
import io
import json
import textwrap
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = sorted(
    path.relative_to(ROOT).as_posix()
    for pattern in (
        "*.py",
        "src/*.py",
        "tests/*.py",
        "scripts/*.py",
        "configs/*.json",
        ".gitignore",
        "requirements.txt",
        "README.md",
        "report.md",
    )
    for path in ROOT.glob(pattern)
)
book = ROOT / "hw03_colab.ipynb"
cells = []


def add(source, code=False, form=False):
    cell = {
        "cell_type": "code" if code else "markdown",
        "id": f"hw03-{len(cells):02d}",
        "metadata": {"cellView": "form"} if form else {},
        "source": textwrap.dedent(source).strip().splitlines(True),
    }
    if code:
        compile("".join(cell["source"]), "<colab>", "exec")
        cell.update(execution_count=None, outputs=[])
    cells.append(cell)


def bundle(paths):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in paths:
            info = zipfile.ZipInfo(name)
            z.writestr(info, (ROOT / name).read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    return stream.getvalue()


add("""
# ДЗ 3 • Обучаем Qwen3.5-0.8B вызывать инструменты

**Первый запуск** · Выберите T4 в настройках среды, оставьте режим **main** и выполните все ячейки. Потребуется доступ к Google Drive, если включено сохранение. Проект уже встроен в блокнот. Нужны только материалы курса и веса Qwen, которые скачаются автоматически.

**Эксперименты** · Для короткой проверки есть режим **smoke**. Режим **main** включает zero-shot, 3-shot и A–E. Для коротких сессий выбирайте **custom** и указывайте этапы через пробел. Например, в первой сессии `zero three A`, во второй `B C`, в третьей `D E`. Продолжайте в той же папке Google Drive.

**Завершение** · Режим **tune** запускает дополнительные сравнения. Затем выберите **final**, чтобы получить два тестовых файла, проверить воспроизводимость и скачать архив. Эталоны теста недоступны. Качество оценивается на dev.
""")
add(
    """
#@title 1. Настройки запуска
MODE = "main" #@param ["smoke", "main", "custom", "tune", "summary", "final"]
STAGES = "zero three A" #@param {type:"string"}
SAVE_TO_DRIVE = True #@param {type:"boolean"}
RUN_FOLDER = "runs_v2" #@param {type:"string"}
WINNER = "best" #@param {type:"string"}

from pathlib import Path
import os, sys, json, subprocess, tempfile
if not RUN_FOLDER or Path(RUN_FOLDER).name != RUN_FOLDER or RUN_FOLDER in {".", ".."}:
    raise ValueError("Укажите имя папки без пути")
if SAVE_TO_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    if not Path("/content/drive/MyDrive").is_dir():
        raise RuntimeError("Google Drive не подключён")
storage = Path("/content/drive/MyDrive" if SAVE_TO_DRIVE else "/content") / "hw03_lora_tools"
runs = storage / RUN_FOLDER
runs.mkdir(exist_ok=True, parents=True)
print("Результаты", runs)
if not SAVE_TO_DRIVE:
    print("После отключения машины локальные результаты будут потеряны.")
if MODE != "summary":
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], text=True)
    print(gpu)
""",
    True,
    True,
)
add(
    """
#@title 2. Распаковать исходники и установить версии из задания
import base64, io, zipfile
project = Path(tempfile.mkdtemp(prefix="hw03_", dir="/content"))
payload = "__PAYLOAD__"
with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload))) as archive:
    archive.extractall(project)
    sources = archive.namelist()
os.chdir(project)
print("Исходники", project)

def run_python(*args):
    # Forward child stdout through the notebook and preserve a log across sessions.
    cmd = [sys.executable, "-u", *map(str,args)]
    with (runs / "run.log").open("a", encoding="utf-8") as log:
        print("Запускаю", *args, flush=True)
        print(">>", *args, file=log, flush=True)
        with subprocess.Popen(cmd, cwd=project, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, errors="replace",
                              env={**os.environ, "HF_HUB_DISABLE_PROGRESS_BARS":"1",
                                   "TQDM_DISABLE":"1"}) as proc:
            for line in proc.stdout:
                print(line, end="", flush=True)
                print(line, end="", file=log, flush=True)
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode, cmd)

if MODE != "summary":
    run_python("-m", "pip", "install", "-q", "-r", "requirements.txt")
    run_python("-c", "import torch, peft, transformers, bitsandbytes, fla; print(torch.__version__, peft.__version__, transformers.__version__); assert torch.cuda.is_available(), 'Выберите GPU'")
run_python("prepare_data.py")
if MODE != "summary":
    run_python("-m", "unittest", "discover", "-s", "tests", "-v")
""".replace("__PAYLOAD__", base64.b64encode(bundle(SOURCES)).decode()),
    True,
    True,
)
add("""
## 3. Обучение и оценка

| Код | Метод | Что сравниваем |
|---|---|---|
| zero, three | Базовая модель | Без примеров и с тремя примерами |
| A, B | LoRA на attention | Ранги 8 и 16 при alpha/r = 2 |
| C | LoRA на всех линейных слоях | Вклад MLP |
| D | QLoRA, 4 бита NF4 | Влияние квантизации |
| E | LoRA и 20% отрицательных примеров | Способность вернуть пустой список |
| E10, E30 | Другая доля отрицательных | 10% и 30% |
| E_lr, E_short, E_alpha | Изменение одного параметра E | Скорость обучения, шаги, alpha |

Каждый запуск сохраняет адаптер и метрики. После прерывания повторите нужный этап. Обучение продолжается с последнего сохранения каждые 75 шагов. Для повторного эксперимента с изменённым кодом задайте новое имя папки. Первый запуск может дольше обычного компилировать ядра.
""")
add(
    """
plans = {"smoke":["smoke"], "main":"zero three A B C D E".split(),
         "custom":STAGES.split(), "tune":"E10 E30 E_lr E_short E_alpha".split(),
         "summary":[], "final":[]}
args = ["run.py", "--runs", runs]
if plans[MODE]:
    args += ["--stages", *plans[MODE]]
if MODE == "final":
    args += ["--final", WINNER]
run_python(*args)
if MODE == "smoke":
    print("Короткий запуск завершён. Метрики по 8 примерам не входят в сравнение.")
    print((runs / "smoke/training.json").read_text())
    print((runs / "smoke/metrics.json").read_text())
    print("Теперь выберите main или custom и снова выполните все ячейки.")
""",
    True,
)
add("""
## 4. Сравнение на dev

Главная метрика — полное совпадение имён и аргументов. Два дополнительных столбца показывают, как модель справляется с запросами с подходящим инструментом и без него. Выбор лучшей конфигурации основан на общей точности.
""")
add(
    """
import pandas as pd
import matplotlib.pyplot as plt
table = pd.read_csv(runs / "details.csv")
if not table.empty:
    table = table.set_index("name").sort_values("dev_accuracy", ascending=False)
    display(table.round(4))
    fig, axes = plt.subplots(1,2,figsize=(14, max(3,0.6*len(table))),layout="constrained")
    acc = table[["dev_accuracy","with_tool","without_tool"]].rename(columns={
        "dev_accuracy":"Все","with_tool":"С инструментом","without_tool":"Без инструмента"})
    (100*acc).plot.barh(ax=axes[0],color=["#125F66","#55AE9E","#E29D48"],width=0.8)
    axes[0].invert_yaxis()
    axes[0].set(xlabel="Точность на dev, %",ylabel="",xlim=(0,100))
    axes[0].legend(loc="upper center",bbox_to_anchor=(0.5,-0.18),ncol=3,fontsize=8)
    for name,row in table.dropna(subset=["peak_memory_gb"]).iterrows():
        x,y=row.train_minutes,100*row.dev_accuracy
        axes[1].scatter(x,y,s=25*row.peak_memory_gb,color="#125F66",alpha=0.7)
        axes[1].annotate(name,(x,y),xytext=(6,5),textcoords="offset points")
    axes[1].margins(0.20)
    axes[1].set(xlabel="Обучение, мин",ylabel="Точность на dev, %",
                title="Площадь точки пропорциональна пиковой памяти")
    fig.savefig(runs/"comparison.png", dpi=150, bbox_inches="tight")
    plt.show()
""",
    True,
)
add("""
## 5. Ошибки и файлы для сдачи

Здесь выводится по возможности по одному примеру каждого типа ошибки. Для отчёта проверьте гипотезы вручную, используя полные описания инструментов в `errors.jsonl`. После **final** в архив попадут отдельные папки с проектом, адаптером и диагностикой. В репозиторий курса поместите только содержимое папки `project`, предварительно дополнив README и отчёт. Опубликуйте адаптер отдельно и укажите ссылку.
""")
add(
    """
if not table.empty:
    eligible = table.drop(index=["zero","three"], errors="ignore")
    if not eligible.empty:
        selected = json.loads((runs/"selection.json").read_text())["name"] if MODE=="final" else eligible.index[0]
        print("Разбор",selected)
        errors = [json.loads(line) for line in (runs/selected/"errors.jsonl").read_text().splitlines()]
        unique = list({r["reason"]:r for r in errors}.values())
        for row in (unique+[r for r in errors if r not in unique])[:5]:
            print(row["id"],row["reason"],row["query"],sep=" · ")
            print("Эталон",row["answers"])
            print("Ответ",row["got"],"\\n")

if MODE == "final":
    target = runs / "hw03_result.zip"
    with zipfile.ZipFile(target,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for path in sources + ["experiments.csv","test_answers_base.jsonl","test_answers.jsonl"]:
            z.write(project/path, "project/"+path)
        for path in (runs/selected/"adapter").rglob("*"):
            if path.is_file():
                z.write(path,"adapter/"+path.relative_to(runs/selected/"adapter").as_posix())
        for pattern in ("details.csv","selection.json","comparison.png","*/training.json",
                        "*/metrics.json","*/inference.json",selected+"/errors.jsonl",
                        selected+"/raw.jsonl",selected+"/final/verification.json"):
            for path in runs.glob(pattern):
                z.write(path,"analysis/"+path.relative_to(runs).as_posix())
    print(target)
    from google.colab import files
    files.download(str(target))
""",
    True,
)

notebook = {
    "cells": cells,
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"name": book.name, "gpuType": "T4", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3", "language": "python"},
    },
}
book.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
(ROOT / "hw03_lora_tools.zip").write_bytes(
    bundle(
        SOURCES + [book.name] + (["experiments.csv"] if (ROOT / "experiments.csv").exists() else [])
    )
)
print(book, len(cells), "cells")
