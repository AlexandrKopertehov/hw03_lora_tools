import json
import tempfile
import unittest
from pathlib import Path

from evaluate import evaluate, validate
from predict import parse_calls
from score import norm_calls
from src.common import SYSTEM, augmented, config, demonstrations, read_rows, user_message


class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read_rows("data/train.jsonl")

    def test_negatives(self):
        for fraction, count in [(0.1, 5556), (0.2, 6250), (0.3, 7143)]:
            data = augmented(self.rows, fraction, 42)
            self.assertEqual(len(data), count)
            self.assertEqual(len({r["id"] for r in data}), count)
            originals = {r["id"]: r for r in self.rows}
            for r in data[5000:]:
                original = originals[r["id"][4:]]
                self.assertEqual(r["answers"], [])
                self.assertTrue(r["tools"])
                self.assertEqual(r["query"], original["query"])
                self.assertFalse(
                    {a["name"] for a in original["answers"]} & {t["name"] for t in r["tools"]}
                )
                if fraction <= 0.2:
                    self.assertEqual(len(original["answers"]), 1)

    def test_config(self):
        self.assertEqual(config("A")["rank"], 8)
        self.assertTrue(config("D")["quantized"])
        self.assertEqual(len(demonstrations()), 3)
        self.assertEqual(len(augmented(self.rows[:32], 0.2, 42)), 40)

    def test_main_settings(self):
        for name in ("smoke", "A", "B", "C", "D", "E"):
            self.assertEqual(config(name)["fp16_init_scale"], 32)
        schema = SYSTEM.split("Output schema: ")[1].split(". ")[0]
        self.assertIsInstance(parse_calls(schema), list)
        row = self.rows[0]
        content = user_message(row)["content"]
        self.assertIn(row["query"], content)
        self.assertTrue(content.endswith("Start with [ and end with ]."))

    def test_parser(self):
        self.assertEqual(parse_calls(" [] "), [])
        for bad in [
            "null",
            "x",
            "{}",
            '[{"name":"a","arguments":[]}]',
            '[{"name":"a","arguments":{"q":NaN}}]',
        ]:
            self.assertIsNone(parse_calls(bad))
        call = '[{"name":"a","arguments":{"x":5}}]'
        self.assertEqual(
            norm_calls(parse_calls(call)), norm_calls(parse_calls(call.replace("5", "5.0")))
        )
        self.assertNotEqual(
            norm_calls(parse_calls(call)), norm_calls(parse_calls(call.replace("5", '"5"')))
        )

    def test_score(self):
        dev = read_rows("data/dev.jsonl")
        preds = [{"id": r["id"], "calls": r["answers"]} for r in dev]
        with self.assertRaises(ValueError):
            validate(preds[:-1], dev)
        with self.assertRaises(ValueError):
            validate(preds + preds[:1], dev)
        with tempfile.TemporaryDirectory() as path:
            folder = Path(path)
            preds[0]["calls"] = None
            (folder / "pred.jsonl").write_text("".join(json.dumps(r) + "\n" for r in preds))
            result = evaluate(folder / "pred.jsonl", "data/dev.jsonl", folder)
            self.assertEqual(result["accuracy"], 299 / 300)
            self.assertEqual(len(read_rows(folder / "errors.jsonl")), 1)
