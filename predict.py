"""Generate calls from arbitrary input rows, without using reference answers."""

import argparse
import json
from pathlib import Path

from score import norm_calls
from src.common import compact, demonstrations, prompt, read_rows


def parse_calls(text):
    try:
        calls = json.loads(text)
        if norm_calls(calls) is None:
            return None
        compact(calls)  # Reject non-finite numbers.
        return calls
    except (ValueError, TypeError, RecursionError):
        return None


def generate(model, tokenizer, rows, examples=(), batch_size=4, max_new_tokens=384):
    import torch

    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        texts = [prompt(tokenizer, row, examples) for row in batch]
        inputs = tokenizer(
            texts,
            padding=True,
            add_special_tokens=False,
            return_token_type_ids=False,
            return_tensors="pt",
        ).to(model.device)
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                do_sample=False,
                num_beams=1,
                use_cache=True,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        answers = tokenizer.batch_decode(
            output[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )
        for row, text in zip(batch, answers, strict=True):
            yield {"id": row["id"], "calls": parse_calls(text)}, text
        if start % 40 == 0:
            print(f"{min(len(rows), start + batch_size)}/{len(rows)}", flush=True)


def main():
    from src.model import get_tokenizer, inference_model

    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shots", type=int, choices=[0, 3], default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--raw", type=Path)
    args = parser.parse_args()
    rows = read_rows(args.input)
    examples = demonstrations() if args.shots else []
    tokenizer = get_tokenizer()
    model = inference_model(args.adapter)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    tmp = args.output.with_suffix(".partial")
    raw = []
    with tmp.open("w", encoding="utf-8") as file:
        for record, text in generate(model, tokenizer, rows, examples, args.batch_size):
            print(compact(record), file=file)
            raw.append(compact({"id": record["id"], "text": text}))
    tmp.replace(args.output)
    if args.raw:
        args.raw.write_text("\n".join(raw) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
