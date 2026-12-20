"""Recompute full-dev scores and check saved predictions without a GPU."""

import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate import validate
from score import norm_calls, score
from src.common import MODEL, REVISION, config, read_rows


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_dev(folder, refs):
    rows = read_rows(folder / "dev_answers.jsonl")
    validate(rows, refs)
    actual = score(rows, refs)
    details = actual.pop("details")
    saved = json.loads((folder / "metrics.json").read_text())
    require(json.loads(json.dumps(actual)) == saved, f"Metrics mismatch in {folder}")
    counts = Counter(len(r["answers"]) for r, d in zip(refs, details) if d["correct"])
    reasons = Counter(d["reason"] for d in details if not d["correct"])
    print(
        folder.name,
        f"{actual['accuracy']:.2%}",
        "valid",
        f"{actual['valid_share']:.2%}",
        "correct by #calls",
        [counts[n] for n in range(4)],
        dict(reasons),
    )
    return actual


def verify_submission(folder, runs):
    inputs = read_rows(ROOT / "data/test_inputs.jsonl")
    require(len(inputs) == 500, "Expected the full test split")
    name = json.loads((runs / "selection.json").read_text())["name"]
    checks = runs / name / "final"
    for filename in ("test_answers_base.jsonl", "test_answers.jsonl"):
        original = (runs if filename == "test_answers_base.jsonl" else checks) / filename
        require((folder / filename).read_bytes() == original.read_bytes(), f"Changed {filename}")
        rows = read_rows(folder / filename)
        require(all(set(r) == {"id", "calls"} for r in rows), f"Unexpected fields in {filename}")
        share = validate(rows, inputs, 0.95 if filename == "test_answers.jsonl" else 0)
        require(
            all(r["calls"] is None or norm_calls(r["calls"]) is not None for r in rows),
            f"{filename}: use null for invalid calls",
        )
        print(filename, len(rows), f"valid={share:.2%}")
    repeated = read_rows(checks / "check.jsonl")
    sample = read_rows(checks / "check_inputs.jsonl")
    require(sample == random.Random(42).sample(inputs, 50), "Check sample differs from run.py")
    validate(repeated, sample)
    require(len(repeated) == 50, "Expected 50 independent predictions")
    lookup = {r["id"]: norm_calls(r["calls"]) for r in rows}
    same = sum(norm_calls(r["calls"]) == lookup[r["id"]] for r in repeated)
    require(same >= 45, f"Repeatability too low: {same}/50")
    saved = json.loads((checks / "verification.json").read_text())
    require(saved == {"name": name, "sample": 50, "repeatability": same / 50}, "Verification mismatch")
    print("Selected", name, "repeatability", f"{same}/50")
    adapter = runs / name / "adapter"
    for filename in ("adapter_model.safetensors", "adapter_config.json", "run_config.json"):
        require((adapter / filename).stat().st_size > 0, f"Empty file {filename}")
    cfg = config(name)
    run_cfg = json.loads((adapter / "run_config.json").read_text())
    require(run_cfg == (cfg | {"revision": REVISION}), "Adapter run configuration mismatch")
    peft = json.loads((adapter / "adapter_config.json").read_text())
    require(peft["base_model_name_or_path"] == MODEL, "Wrong base model")
    require(peft["r"] == cfg["rank"] and peft["lora_alpha"] == cfg["alpha"], "Wrong LoRA settings")
    require(len((folder / "report.md").read_text().split()) <= 1500, "Report exceeds 1500 words")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--submission", type=Path, help="Verify final package as well")
    args = parser.parse_args()
    refs = read_rows(ROOT / "data/dev.jsonl")
    csv_path = (args.submission or args.runs) / "experiments.csv"
    with csv_path.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    names = {r["name"] for r in rows}
    require(rows and len(rows) == len(names), "Empty comparison or duplicate names")
    for row in rows:
        folder = args.runs / row["name"]
        scores = verify_dev(folder, refs)
        require(abs(scores["accuracy"] - float(row["dev_accuracy"])) < 1e-8, str(folder))
        if row["name"] not in ("zero", "three"):
            metadata = json.loads((folder / "training.json").read_text())
            for key in ("trainable_params", "train_minutes", "peak_memory_gb"):
                require(float(row[key]) == metadata[key] > 0, f"{folder}: inconsistent {key}")
            require(metadata["steps"] > metadata["skipped"], f"No updates in {folder}")
    if args.submission:
        require({"zero", "three", "A", "B", "C", "D", "E"} <= names, "Missing a planned run")
        require(csv_path.read_bytes() == (args.runs / "experiments.csv").read_bytes(), "CSV mismatch")
        verify_submission(args.submission, args.runs)


if __name__ == "__main__":
    main()
