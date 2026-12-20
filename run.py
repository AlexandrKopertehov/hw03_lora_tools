"""Run independent processes to release all GPU memory between experiments."""

import argparse
import csv
import hashlib
import json
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

from evaluate import evaluate, validate
from score import norm_calls
from src.common import compact, config, read_rows, save_json

BASES = ("zero", "three")
FIELDS = ["name", "trainable_params", "train_minutes", "peak_memory_gb", "dev_accuracy"]


def command(*args):
    print(">>", *args, flush=True)
    subprocess.run([sys.executable, "-u", *map(str, args)], check=True)


def predict(adapter, source, output, *extra):
    command("predict.py", "--adapter", adapter, "--input", source, "--output", output, *extra)


def subset(source, target, n):
    selected = random.Random(42).sample(read_rows(source), n)
    target.write_text("".join(compact(r) + "\n" for r in selected), encoding="utf-8")


def experiment(root, name):
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    source = Path("data/dev.jsonl")
    if name == "smoke":
        subset(source, folder / "sample.jsonl", 8)
        source = folder / "sample.jsonl"
    adapter = "none"
    if name not in BASES:
        command("train.py", "--runs", root, "--config", name)
        adapter = folder / "adapter"
    output = folder / "dev_answers.jsonl"
    if not output.exists():
        start = time.monotonic()
        predict(
            adapter,
            source,
            output,
            "--shots",
            "3" if name == "three" else "0",
            "--raw",
            folder / "raw.jsonl",
        )
        save_json(folder / "inference.json", {"seconds_including_load": time.monotonic() - start})
    evaluate(output, source, folder)


def summarize(root):
    rows = []
    for path in sorted(root.glob("*/metrics.json")):
        name = path.parent.name
        if name == "smoke":
            continue
        scores = json.loads(path.read_text())
        if scores["n"] != 300:
            continue
        stats = {"trainable_params": 0, "train_minutes": 0, "peak_memory_gb": ""}
        if name not in BASES:
            stats = json.loads((path.parent / "training.json").read_text())
            if stats["config"] != config(name):
                raise ValueError(f"Outdated results for {name}. Use a separate --runs directory.")
        rows.append(
            dict(
                name=name,
                dev_accuracy=scores["accuracy"],
                **{k: stats[k] for k in FIELDS[1:-1]},
                names=scores["name_accuracy"],
                valid=scores["valid_share"],
                with_tool=scores["by_group"]["с инструментом"][0],
                without_tool=scores["by_group"]["без инструмента"][0],
            )
        )
    for filename, fields in [
        ("experiments.csv", FIELDS),
        ("details.csv", list(rows[0]) if rows else FIELDS),
    ]:
        with (root / filename).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    print((root / "details.csv").read_text())
    return rows


def finalize(root, selection, rows):
    candidates = [r for r in rows if r["name"] not in BASES]
    names = {r["name"] for r in rows}
    if not candidates:
        raise ValueError("Run at least one adapter experiment first.")
    missing = {*BASES, "A", "B", "C", "D", "E"} - names
    if missing:
        print("Incomplete comparison. Remaining planned runs:", sorted(missing))
    best = (
        max(candidates, key=lambda x: x["dev_accuracy"])["name"]
        if selection == "best"
        else selection
    )
    if best not in {r["name"] for r in candidates}:
        raise ValueError("Unknown or unevaluated adapter")
    print("Selected:", best, flush=True)
    folder = root / best
    dest = folder / "final"
    dest.mkdir(exist_ok=True)
    source = Path("data/test_inputs.jsonl")
    adapter = folder / "adapter"
    output = dest / "test_answers.jsonl"
    for model, path in [("none", root / "test_answers_base.jsonl"), (adapter, output)]:
        if not path.exists():
            predict(model, source, path)
        share = validate(read_rows(path), read_rows(source), 0.95 if model != "none" else 0)
        print(path.name, f"valid={share:.2%}")
    subset(source, dest / "check_inputs.jsonl", 50)
    predict(adapter, dest / "check_inputs.jsonl", dest / "check.jsonl")
    checks = read_rows(dest / "check.jsonl")
    validate(checks, read_rows(dest / "check_inputs.jsonl"))
    expected = {r["id"]: norm_calls(r["calls"]) for r in read_rows(output)}
    same = sum(norm_calls(r["calls"]) == expected[r["id"]] for r in checks) / len(checks)
    print(f"Repeatability: {same:.2%}")
    save_json(
        dest / "verification.json", {"name": best, "repeatability": same, "sample": len(checks)}
    )
    if same < 0.9:
        raise RuntimeError("Repeatability below 90%; investigate before submission")
    for path in [root / "test_answers_base.jsonl", output, root / "experiments.csv"]:
        shutil.copyfile(path, Path(path.name))
    save_json(root / "selection.json", {"name": best})
    print("Adapter:", adapter)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--stages", nargs="+", default=[])
    parser.add_argument("--final", help="best or name of a completed run")
    args = parser.parse_args()
    args.runs.mkdir(parents=True, exist_ok=True)
    sources = [
        Path(p)
        for p in (
            "train.py",
            "predict.py",
            "src/common.py",
            "src/model.py",
            "requirements.txt",
            "prepare_data.py",
        )
    ]
    fingerprint = hashlib.sha256(b"".join(p.read_bytes() for p in sources)).hexdigest()
    marker = args.runs / "pipeline.sha256"
    if marker.exists() and marker.read_text() != fingerprint:
        raise ValueError("Code changed. Use a new --runs directory to avoid mixing experiments.")
    if not marker.exists():
        marker.write_text(fingerprint)
    for name in args.stages:
        if name not in BASES:
            config(name)
        experiment(args.runs, name)
        summarize(args.runs)
    if not args.stages or args.final:
        rows = summarize(args.runs)
        if args.final:
            finalize(args.runs, args.final, rows)


if __name__ == "__main__":
    main()
