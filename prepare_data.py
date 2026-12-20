"""Download only the three frozen course splits and check their integrity."""

import hashlib
import urllib.request
from collections import Counter
from pathlib import Path

from src.common import augmented, read_rows

URL = "https://raw.githubusercontent.com/Dustin-RS/LLM_MIPT/1347d27bbeef34551cee8e9ac4983541487af2f4/homeworks/hw03_lora_tools/data/"
HASHES = {
    "train": "57690995b6177670a1ad524a2a8b8d0f0a6db6ad58d401b0c92ed262c6c32c1b",
    "dev": "a602738888273e8690a75e2e3427a115d45112cad1800374749c568d78b905db",
    "test_inputs": "b3ae1cc7d8a05f19eea416c3c41d112c1a41a98320abdbdb6c7eca3adeeee1fa",
}


def prepare():
    Path("data").mkdir(exist_ok=True)
    seen = set()
    for part, digest in HASHES.items():
        path = Path("data", part + ".jsonl")
        if not path.exists():
            with urllib.request.urlopen(URL + path.name, timeout=90) as response:
                raw = response.read()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f"Download failed integrity check: {part}")
            path.write_bytes(raw)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected data in {path}. Move it aside and retry.")
        rows = read_rows(path)
        queries = {r["query"] for r in rows}
        if seen & queries:
            raise ValueError("Overlapping queries")
        seen.update(queries)
        counts = Counter(len(r["answers"]) for r in rows if "answers" in r)
        print(part, len(rows), "calls:", dict(sorted(counts.items())))
        if part == "train":
            for ratio in (0.1, 0.2, 0.3):
                print(f"  negatives {ratio:.0%}: {len(augmented(rows, ratio, 42))} total")


if __name__ == "__main__":
    prepare()
