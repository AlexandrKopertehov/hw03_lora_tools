"""Single-GPU SFT with completion-only cross entropy and restartable optimizer state."""

import argparse
import importlib.metadata
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from transformers import get_cosine_schedule_with_warmup, set_seed

from src.common import REVISION, augmented, config, encode, read_rows, save_json
from src.model import attach_adapter, get_tokenizer, load_base


def batch_loss(model, batch, pad, device):
    # Right padding. Only the suffix starting at the first next-token prediction
    # needs a vocabulary projection. Avoid [batch, full_prompt, 248320] logits.
    width = max(len(ids) for ids, _ in batch)
    start = min(p for _, p in batch)
    inputs, masks, labels = [], [], []
    for ids, p in batch:
        extra = width - len(ids)
        inputs.append(ids + [pad] * extra)
        masks.append([1] * len(ids) + [0] * extra)
        labels.append([-100] * (p - start) + ids[p:] + [-100] * extra)
    logits = model(
        input_ids=torch.tensor(inputs, device=device),
        attention_mask=torch.tensor(masks, device=device),
        use_cache=False,
        logits_to_keep=width - start + 1,
    ).logits
    target = torch.tensor(labels, device=device)
    return F.cross_entropy(logits[:, :-1].float().transpose(1, 2), target, ignore_index=-100)


def schedule(items, cfg):
    rng = random.Random(cfg["seed"])
    size = cfg["batch"] * cfg["accumulation"]
    steps = []
    for _ in range(cfg["epochs"]):
        # Shuffle local buckets of similar lengths, then the update order.
        ordered = sorted(items, key=lambda x: len(x[0]))
        buckets = [ordered[i : i + size * 2] for i in range(0, len(items), size * 2)]
        for bucket in buckets:
            rng.shuffle(bucket)
        flat = [row for bucket in buckets for row in bucket]
        epoch = [flat[i : i + size] for i in range(0, len(flat), size)]
        rng.shuffle(epoch)
        steps.extend(epoch)
    return steps[: cfg["max_steps"]]


def train(cfg, folder):
    folder.mkdir(parents=True, exist_ok=True)
    metadata = folder / "training.json"
    if metadata.exists():
        if json.loads(metadata.read_text())["config"] != cfg:
            raise ValueError("Configuration changed. Choose a new run directory.")
        print("Already trained:", folder)
        return
    set_seed(cfg["seed"])
    rows = read_rows("data/train.jsonl")[: cfg["limit"]]
    rows = augmented(rows, cfg["negatives"], cfg["seed"])
    tokenizer = get_tokenizer()
    items = [encode(tokenizer, row) for row in rows]
    print(f"{len(items)} examples, longest: {max(len(x) for x, _ in items)} tokens")
    steps = schedule(items, cfg)
    model = attach_adapter(load_base(cfg["quantized"], training=True), cfg)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    count = sum(p.numel() for p in params)
    model.print_trainable_parameters()
    optimizer = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, min(len(steps) - 1, math.ceil(len(steps) * cfg["warmup"])), len(steps)
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=cfg["fp16_init_scale"])
    state_path = folder / "resume.pt"
    previous_time = peak = offset = skipped = 0
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        if state["config"] != cfg or state["revision"] != REVISION:
            raise ValueError("Resume configuration mismatch")
        set_peft_model_state_dict(model, state["adapter"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["gpu_rng"])
        offset, previous_time, peak, skipped = (
            state[k] for k in ("step", "seconds", "peak", "skipped")
        )
        print("Resuming after step", offset)
        del state
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.monotonic()
    for step, group in enumerate(steps[offset:], offset + 1):
        optimizer.zero_grad(set_to_none=True)
        size = cfg["batch"]
        total_loss = torch.zeros((), device="cuda")
        for i in range(0, len(group), size):
            batch = group[i : i + size]
            with torch.autocast("cuda", dtype=torch.float16):
                loss = batch_loss(model, batch, tokenizer.pad_token_id, "cuda")
                loss = loss * (len(batch) / len(group))
            total_loss += loss.detach()
            scaler.scale(loss).backward()
        if not torch.isfinite(total_loss):
            raise FloatingPointError(f"Nonfinite loss at step {step}")
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= old_scale:
            scheduler.step()
        else:
            skipped += 1
        if step == 1 or step % 10 == 0 or step == len(steps):
            print(
                f"{step}/{len(steps)} loss={total_loss.item():.4f} skipped={skipped} "
                f"peak={torch.cuda.max_memory_allocated() / 1e9:.2f} GB",
                flush=True,
            )
        if step % 75 == 0 and step < len(steps):
            torch.cuda.synchronize()
            tmp = state_path.with_suffix(".tmp")
            torch.save(
                {
                    "config": cfg,
                    "revision": REVISION,
                    "step": step,
                    "skipped": skipped,
                    "seconds": previous_time + time.monotonic() - start,
                    "peak": max(peak, torch.cuda.max_memory_allocated()),
                    "adapter": get_peft_model_state_dict(model),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "cpu_rng": torch.get_rng_state(),
                    "gpu_rng": torch.cuda.get_rng_state(),
                },
                tmp,
            )
            tmp.replace(state_path)
    torch.cuda.synchronize()
    seconds = previous_time + time.monotonic() - start
    if skipped == len(steps):
        raise RuntimeError("No optimizer updates succeeded")
    dest = folder / "adapter"
    model.save_pretrained(dest, safe_serialization=True, save_embedding_layers=False)
    save_json(dest / "run_config.json", cfg | {"revision": REVISION})
    stats = {
        "config": cfg,
        "trainable_params": count,
        "train_minutes": round(seconds / 60, 3),
        "peak_memory_gb": round(max(peak, torch.cuda.max_memory_allocated()) / 1e9, 3),
        "gpu": torch.cuda.get_device_name(),
        "revision": REVISION,
        "examples": len(rows),
        "steps": len(steps),
        "optimizer_updates": len(steps) - skipped,
        "skipped": skipped,
        "versions": {
            k: importlib.metadata.version(k)
            for k in ("torch", "transformers", "peft", "accelerate", "bitsandbytes", "fla-core")
        },
    }
    save_json(metadata, stats)
    state_path.unlink(missing_ok=True)
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Name in configs/experiments.json")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    train(config(args.config), args.runs / args.config)
