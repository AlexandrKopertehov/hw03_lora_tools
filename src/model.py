"""One text-only model class for SFT and generation."""

import json
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.common import MODEL, REVISION

ATTENTION = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
    "out_proj",
]


def get_tokenizer():
    return AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")


def load_base(quantized=False, training=False):
    if not torch.cuda.is_available():
        raise RuntimeError("Выберите GPU T4 в настройках среды выполнения Colab.")
    kwargs = {"dtype": torch.float32 if training and not quantized else torch.float16}
    if quantized:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
    return AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, device_map={"": 0}, **kwargs
    )


def attach_adapter(model, cfg):
    if cfg["quantized"]:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    targets = ATTENTION if cfg["target"] == "attention" else "all-linear"
    model = get_peft_model(
        model,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=cfg["rank"],
            lora_alpha=cfg["alpha"],
            lora_dropout=cfg["dropout"],
            target_modules=targets,
            bias="none",
        ),
    )
    if any("lora_" not in k for k, p in model.named_parameters() if p.requires_grad):
        raise RuntimeError("Base weights must remain frozen")
    return model


def inference_model(adapter):
    if adapter == "none":
        return load_base().eval()
    meta = Path(adapter) / "run_config.json"
    if not Path(adapter).is_dir():
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError

        try:
            meta = Path(hf_hub_download(adapter, "run_config.json"))
        except EntryNotFoundError:
            pass
    quantized = json.loads(meta.read_text())["quantized"] if meta.exists() else False
    return PeftModel.from_pretrained(load_base(quantized), adapter).eval()
