"""Shared settings and exact data for the final comparison."""
import json
import os
import sys
from pathlib import Path
import torch
from common import ROOT, read, sha

OUT = ROOT / "final"
BASE = ROOT / "models" / "base"
CFG = read("config.json")
SEED = 42
DTYPE = torch.float16
TARGETS = ["to_q", "to_k", "to_v", "to_out.0"]
STYLE = CFG["style_prompt"]
TRAIN = [r for r in read("data/manifest.json")["style_images"] if r["split"] == "train"]
RANKS = (4, 16, 8)


def device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    raise RuntimeError("Нужен GPU с Metal/MPS либо CUDA.")


def sync(dev):
    if dev == "mps":
        torch.mps.synchronize()
    elif dev == "cuda":
        torch.cuda.synchronize()


def atomic_json(p, value):
    p = Path(p)
    p.parent.mkdir(exist_ok=True, parents=True)
    temp = p.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(temp, p)


def data_key():
    return dict(train=[(r["row_idx"], r["sha256"]) for r in TRAIN],
                captions=sha(ROOT / "data/train_captions.json"), suffix=STYLE,
                base=read("outputs/model_revisions.json")[CFG["base"]])


def attach(unet, rank):
    from peft import LoraConfig
    unet.requires_grad_(False)
    unet.add_adapter(LoraConfig(r=rank, lora_alpha=rank, lora_dropout=0.,
                               target_modules=TARGETS, init_lora_weights=True,
                               bias="none"), adapter_name="style")
    return {k: v for k, v in unet.named_parameters() if v.requires_grad}
