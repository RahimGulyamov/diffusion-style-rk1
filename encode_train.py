"""Cache the frozen encoders' outputs. Resample the posterior at every update."""
import hashlib
import json
import numpy as np
from PIL import Image
import torch
from transformers import CLIPTextModel, CLIPTokenizer
from diffusers import AutoencoderKL
from safetensors.torch import save_file
from common import ROOT, check_data, read
from final_core import BASE, TRAIN, STYLE, data_key, device, DTYPE, sync

CACHE = ROOT / "tmp" / "train_posterior.safetensors"


def key():
    return hashlib.sha256(json.dumps(data_key(), sort_keys=True).encode()).hexdigest()


@torch.no_grad()
def encode():
    check_data()
    captions = read("data/train_captions.json")
    assert len(TRAIN) == len(captions) == 40
    dev = device()
    vae = AutoencoderKL.from_pretrained(BASE/"vae", variant="fp16",
            torch_dtype=torch.float32, use_safetensors=True).eval().requires_grad_(False).to(dev)
    encoder = CLIPTextModel.from_pretrained(BASE/"text_encoder", variant="fp16",
            torch_dtype=DTYPE, use_safetensors=True).eval().requires_grad_(False).to(dev)
    tokenizer = CLIPTokenizer.from_pretrained(BASE/"tokenizer")
    means, stds, texts = [], [], []
    for i, row in enumerate(TRAIN):
        image = Image.open(ROOT/"data"/row["path"]).convert("RGB")
        x = torch.from_numpy(np.asarray(image, dtype=np.float32)/127.5-1)
        posterior = vae.encode(x.permute(2,0,1).unsqueeze(0).to(dev)).latent_dist
        means.append(posterior.mean.cpu() * vae.config.scaling_factor)
        stds.append(posterior.std.cpu() * vae.config.scaling_factor)
        caption = captions[str(row["row_idx"])] + STYLE
        ids = tokenizer(caption, padding="max_length", max_length=77,
                        truncation=True, return_tensors="pt").input_ids
        texts.append(encoder(ids.to(dev)).last_hidden_state.cpu())
        print(i+1, row["row_idx"], caption, flush=True)
    sync(dev)
    parts = {"mu": torch.cat(means), "sd": torch.cat(stds), "text": torch.cat(texts)}
    assert all(torch.isfinite(v).all() for v in parts.values())
    CACHE.parent.mkdir(exist_ok=True)
    save_file(parts, str(CACHE), metadata={"key":key()})
    print("Cached", {k: list(v.shape) for k,v in parts.items()}, flush=True)


if __name__ == "__main__":
    encode()
