"""Small random Qwen model. This checks mechanics only, never benchmark accuracy."""

import tempfile
import unittest

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, Qwen3_5TextConfig

from src.common import config
from src.model import attach_adapter
from train import batch_loss, schedule


def tiny():
    cfg = Qwen3_5TextConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        layer_types=["linear_attention", "full_attention"],
        eos_token_id=1,
        pad_token_id=0,
    )
    torch.manual_seed(42)
    return AutoModelForCausalLM.from_config(cfg)


class Model(unittest.TestCase):
    def test_loss_and_roundtrip(self):
        torch.set_num_threads(1)
        batch = [([2, 4, 6, 3, 1], 2), ([2, 7, 5, 1], 3)]
        model = attach_adapter(tiny(), config("E")).eval()
        loss = batch_loss(model, batch, 0, "cpu")
        full = model(
            input_ids=torch.tensor([[2, 4, 6, 3, 1], [2, 7, 5, 1, 0]]),
            attention_mask=torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 1, 0]]),
            use_cache=False,
            labels=torch.tensor([[-100, -100, 6, 3, 1], [-100, -100, -100, 1, -100]]),
        ).loss
        torch.testing.assert_close(loss, full)
        loss.backward()
        trainable = [p for p in model.parameters() if p.requires_grad]
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in trainable))
        torch.optim.AdamW(trainable, lr=0.001).step()
        with tempfile.TemporaryDirectory() as folder:
            model.save_pretrained(folder, save_embedding_layers=False)
            restored = PeftModel.from_pretrained(tiny(), folder).eval()
            torch.testing.assert_close(
                batch_loss(model, batch, 0, "cpu"), batch_loss(restored, batch, 0, "cpu")
            )
            self.assertGreater(
                restored.generate(
                    torch.tensor([[2, 3, 4]]), max_new_tokens=3, do_sample=False
                ).shape[1],
                3,
            )

    def test_attention(self):
        model = attach_adapter(tiny(), config("A"))
        names = [name for name, p in model.named_parameters() if p.requires_grad]
        for kind in ("linear_attn", "self_attn"):
            self.assertTrue(any(kind in n for n in names))
        self.assertFalse(any("mlp" in n for n in names))

    def test_steps(self):
        items = [([1], 1)] * 6250
        self.assertEqual(len(schedule(items, config("E"))), 391)
        self.assertEqual(len(schedule(items, config("E_short"))), 313)
