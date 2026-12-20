"""Generate greedy predictions on Apple Silicon with resumable, atomic batches."""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from evaluate import validate
from predict import generate, parse_calls
from src.common import MODEL, REVISION, compact, read_rows, save_json


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def predict_mac(args):
    if not torch.backends.mps.is_available():
        raise RuntimeError("Run on a Mac with Metal support")
    if args.batch_size < 1:
        raise ValueError("Expected a positive batch size")
    rows = read_rows(args.input)
    output = args.output
    output.parent.mkdir(exist_ok=True, parents=True)
    state = output.with_suffix(".state.json")
    raw = output.with_suffix(".raw.jsonl")
    adapter = Path(args.adapter) if args.adapter != "none" else None
    if adapter and (adapter / "run_config.json").exists():
        cfg = json.loads((adapter / "run_config.json").read_text())
        if cfg["quantized"] or cfg["revision"] != REVISION:
            raise ValueError("Expected an unquantized adapter for the pinned revision")
    info = {
        "input_sha256": sha(args.input),
        "revision": REVISION,
        "batch_size": args.batch_size,
        "adapter_sha256": sha(adapter / "adapter_model.safetensors")
        if adapter
        else None,
        "adapter_config_sha256": sha(adapter / "adapter_config.json")
        if adapter
        else None,
        "source_sha256": [sha(p) for p in (__file__, "src/common.py", "predict.py")],
        "torch": str(torch.__version__),
        "device": "mps",
        "base": args.base,
    }
    if state.exists():
        if json.loads(state.read_text()) != info:
            raise ValueError(
                f"Different run settings. Use a fresh output path: {output}"
            )
    elif output.exists() or raw.exists():
        raise FileExistsError(f"Refusing to overwrite existing predictions: {output}")
    else:
        save_json(state, info)
    saved = read_rows(raw) if raw.exists() else []
    if [r["id"] for r in saved] != [r["id"] for r in rows[: len(saved)]]:
        raise ValueError("Incomplete checkpoint or different input order")
    if len(saved) < len(rows):
        if output.exists():
            raise ValueError("Finished output exists but checkpoint is incomplete")
        print(f"Starting {output} at {len(saved)}/{len(rows)} on MPS", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(
            args.base, revision=REVISION, padding_side="left"
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.base, revision=REVISION, dtype=torch.float16, device_map={"": "mps"}
        )
        if adapter:
            model = PeftModel.from_pretrained(model, str(adapter))
        model.eval()
        begin = time.monotonic()
        generator = generate(
            model, tokenizer, rows[len(saved) :], batch_size=args.batch_size
        )
        for record, text in generator:
            saved.append({"id": record["id"], "text": text})
            if len(saved) % args.batch_size == 0 or len(saved) == len(rows):
                write_rows(raw, saved)
                print(
                    f"{output.name} {len(saved)}/{len(rows)} {time.monotonic() - begin:.1f}s",
                    flush=True,
                )
    predictions = [{"id": r["id"], "calls": parse_calls(r["text"])} for r in saved]
    valid = validate(predictions, rows)
    if output.exists() and read_rows(output) != predictions:
        raise ValueError(f"Saved output differs from raw responses: {output}")
    write_rows(output, predictions)
    print(f"{output} valid={valid:.2%}", flush=True)


def write_rows(path, rows):
    tmp = path.with_suffix(".partial")
    tmp.write_text("".join(compact(r) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base", default=MODEL, help="HF model or local copy of the pinned revision"
    )
    parser.add_argument("--adapter", required=True, help="Local PEFT directory or none")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    predict_mac(parser.parse_args())
