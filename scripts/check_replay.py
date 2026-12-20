"""Reproduce the 50-row test sample and compare predictions without hidden labels."""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import validate
from score import norm_calls
from src.common import compact, read_rows


def compare(original, replay, sample):
    validate(replay, sample)
    expected = {r["id"]: norm_calls(r["calls"]) for r in original}
    same = both_null = 0
    for row in replay:
        got = norm_calls(row["calls"])
        if got == expected[row["id"]]:
            same += 1
            both_null += int(got is None)
    return same, both_null


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--make-sample", type=Path, help="Write 50 random inputs")
    mode.add_argument("--replay", type=Path, help="Predictions for the same sample")
    args = parser.parse_args()
    inputs = read_rows("data/test_inputs.jsonl")
    if len(inputs) != 500:
        raise ValueError("Expected 500 test inputs")
    sample = random.Random(42).sample(inputs, 50)
    if args.make_sample:
        args.make_sample.parent.mkdir(parents=True, exist_ok=True)
        with args.make_sample.open("x", encoding="utf-8") as file:
            for row in sample:
                print(compact(row), file=file)
        return
    original = read_rows("test_answers.jsonl")
    validate(original, inputs, 0.95)
    same, invalid = compare(original, read_rows(args.replay), sample)
    print(f"Matching predictions: {same}/50. Invalid on both runs: {invalid}.")
    if same < 45:
        raise SystemExit("Repeatability below 90%")


if __name__ == "__main__":
    main()
