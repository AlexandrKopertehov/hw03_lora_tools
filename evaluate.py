"""Use the unmodified official scorer for dev and validate test artifacts."""

import argparse
from pathlib import Path

from score import norm_calls, score
from src.common import compact, read_rows, save_json


def validate(rows, refs, min_valid=0.0):
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids) or set(ids) != {r["id"] for r in refs}:
        raise ValueError("Missing, extra or duplicate ids")
    if any("calls" not in p for p in rows):
        raise ValueError("Missing calls field")
    share = sum(norm_calls(r["calls"]) is not None for r in rows) / len(refs)
    if share < min_valid:
        raise ValueError(f"Only {share:.2%} valid calls")
    return share


def evaluate(pred, ref, out):
    rows, refs = read_rows(pred), read_rows(ref)
    validate(rows, refs)
    summary = score(rows, refs)
    details = summary.pop("details")
    expected = {r["id"]: r for r in refs}
    got = {r["id"]: r["calls"] for r in rows}
    out.mkdir(parents=True, exist_ok=True)
    with (out / "errors.jsonl").open("w", encoding="utf-8") as file:
        for item in details:
            if not item["correct"]:
                key = item["id"]
                print(
                    compact(expected[key] | {"reason": item["reason"], "got": got[key]}), file=file
                )
    save_json(out / "metrics.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", required=True, type=Path)
    parser.add_argument("--ref", default=Path("data/dev.jsonl"), type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    print(evaluate(args.pred, args.ref, args.out))
