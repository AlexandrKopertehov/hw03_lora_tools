"""Shared input format and experiment configuration. No GPU dependencies."""

import json
import random
from pathlib import Path

MODEL = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
SYSTEM = (
    "Select the tools needed to fulfill the user request. Return exactly one JSON array. "
    "Even a single call must be inside square brackets. "
    'Output schema: [{"name":"function_name","arguments":{"parameter":"value"}}]. '
    "Use only the supplied functions and their exact parameter names. "
    "Match JSON types: keep strings quoted, numbers and booleans unquoted. "
    "Omit unspecified optional arguments. Include each requested call once, "
    "including separate calls for distinct inputs. Stop after the last requested call. "
    "If none of the tools fits, return []. No prose, markdown, or XML."
)


def read_rows(path):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(s) for s in f if s.strip()]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"{path}: empty file or duplicate id")
    return rows


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def config(name):
    settings = json.loads(Path("configs/experiments.json").read_text())
    return settings["defaults"] | settings["runs"][name] | {"name": name}


def augmented(rows, fraction, seed):
    """Add negatives, always leaving at least one distractor. Prefer single calls."""
    rng = random.Random(seed)
    n = round(len(rows) * fraction / (1 - fraction))
    singles, multiples = [], []
    for r in rows:
        wanted = {c["name"] for c in r["answers"]}
        remaining = [t for t in r["tools"] if t["name"] not in wanted]
        if remaining and wanted:
            target = singles if len(r["answers"]) == 1 else multiples
            target.append(r | {"id": "neg_" + r["id"], "tools": remaining, "answers": []})
    rng.shuffle(singles)
    rng.shuffle(multiples)
    pool = singles + multiples
    if n > len(pool):
        raise ValueError(f"Only {len(pool)} negatives available, need {n}")
    return list(rows) + pool[:n]


def user_message(row):
    return {
        "role": "user",
        "content": (
            "Tools: " + compact(row["tools"]) + "\nRequest: " + row["query"]
            + "\nReturn only the JSON array. Start with [ and end with ]."
        ),
    }


def demonstrations():
    by_id = {r["id"]: r for r in read_rows("data/train.jsonl")}
    return [by_id[i] for i in ("tr_1753", "tr_1839", "tr_2124")]


def prompt(tokenizer, row, examples=()):
    messages = [{"role": "system", "content": SYSTEM}]
    for item in examples:
        messages.extend(
            [user_message(item), {"role": "assistant", "content": compact(item["answers"])}]
        )
    messages.append(user_message(row))
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def encode(tokenizer, row):
    prefix = tokenizer.encode(prompt(tokenizer, row), add_special_tokens=False)
    answer = tokenizer.encode(compact(row["answers"]), add_special_tokens=False)
    return prefix + answer + [tokenizer.eos_token_id], len(prefix)
