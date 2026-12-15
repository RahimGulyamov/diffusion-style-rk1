"""Train SD 1.5 UNet LoRA only. Reproducible CPU draws shared between ranks."""
import argparse
import gc
import hashlib
import json
import time
import platform
import subprocess
import sys
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from diffusers import UNet2DConditionModel, DDPMScheduler
from safetensors import safe_open
from safetensors.torch import save_file, load_file
from common import ROOT, sha, check_data
from final_core import OUT, BASE, TRAIN, SEED, DTYPE, TARGETS, device, sync, attach, atomic_json
from encode_train import CACHE, key, encode


def fingerprint(weights):
    digest = hashlib.sha256()
    for name, p in weights:
        digest.update(name.encode())
        digest.update(p.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def get_draws(updates):
    # Independent of the number of parameters used to initialise each LoRA.
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    n = len(TRAIN)
    for _ in range((updates+n-1)//n):
        for i in torch.randperm(n, generator=generator).tolist():
            yield (i, torch.randint(0, 1000, (1,), generator=generator),
                   torch.randn((1,4,64,64), generator=generator),
                   torch.randn((1,4,64,64), generator=generator))


def train(rank, steps, dev, data):
    run = OUT/"training"/f"r{rank}"
    run.mkdir(exist_ok=True, parents=True)
    if (run/"summary.json").exists():
        raise RuntimeError(f"{run} contains a completed experiment. Move it before retraining.")
    cfg = dict(rank=rank, alpha=rank, targets=TARGETS, updates=steps, batch_size=1,
               accumulation=1, warmup=10, lr=1.e-4, seed=SEED, weight_decay=0.01,
               grad_clip=1., loss_scale=32., precision="FP16 UNet + FP32 LoRA, loss and AdamW",
               checkpointing=True, encoder_cache=key(), train_examples=len(TRAIN),
               base_sha256=sha(BASE/"unet/diffusion_pytorch_model.fp16.safetensors"))
    atomic_json(run/"config.json", cfg)
    torch.manual_seed(SEED)
    net = UNet2DConditionModel.from_pretrained(BASE/"unet", variant="fp16",
            torch_dtype=DTYPE, use_safetensors=True)
    schedule = DDPMScheduler.from_pretrained(BASE/"scheduler")
    assert schedule.config.prediction_type == "epsilon"
    # Copy small trainable matrices to float32 before moving to the GPU.
    weights = attach(net, rank)
    assert weights and all(".lora_" in name and ".style." in name for name in weights)
    for p in weights.values():
        p.data = p.data.float()
    net.train().to(dev)
    net.enable_gradient_checkpointing()
    assert net.is_gradient_checkpointing
    weights = {k:v for k,v in net.named_parameters() if v.requires_grad}
    assert all(v.dtype == torch.float32 and ".lora_" in k for k,v in weights.items())
    frozen = [(k,p) for k,p in net.named_parameters() if not p.requires_grad]
    initial_base = fingerprint(frozen)
    initial_lora = fingerprint(weights.items())
    params = list(weights.values())
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"], foreach=False)
    n = sum(p.numel() for p in params)
    print(f"r={rank} trainable={n:,} frozen={len(frozen)} checkpointing={net.is_gradient_checkpointing}", flush=True)
    rows = []
    sync(dev)
    start = time.perf_counter()
    path = run/"steps.jsonl"
    with path.open("w") as log:
        for step, (i,t,posterior_noise,epsilon) in enumerate(get_draws(steps), start=1):
            if step > steps:
                break
            lr = cfg["lr"] * min(1.,step/cfg["warmup"])
            opt.param_groups[0]["lr"] = lr
            # The posterior already includes the SD 1.5 latent scaling factor.
            z = data["mu"][i:i+1] + data["sd"][i:i+1] * posterior_noise
            noisy = schedule.add_noise(z, epsilon, t)
            text = data["text"][i:i+1].to(dev, dtype=DTYPE)
            opt.zero_grad(set_to_none=True)
            pred = net(noisy.to(dev, dtype=DTYPE), t.to(dev), encoder_hidden_states=text).sample
            loss = F.mse_loss(pred.float(), epsilon.to(dev))
            (loss * cfg["loss_scale"]).backward()
            for p in params:
                if p.grad is not None:
                    p.grad.div_(cfg["loss_scale"])
            norm = torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip"], foreach=False,
                                                  error_if_nonfinite=True)
            loss_value, g = float(loss.detach().cpu()), float(norm.detach().cpu())
            if not g > 0 or not 0 <= loss_value < float("inf"):
                raise RuntimeError(f"Invalid update {step}, loss={loss_value}, norm={g}")
            opt.step()
            sync(dev)
            elapsed = time.perf_counter()-start
            row = dict(step=step,row_idx=TRAIN[i]["row_idx"],t=int(t.item()),loss=loss_value,
                       grad_norm=g,lr=lr,elapsed=elapsed)
            rows.append(row)
            print(json.dumps(row), file=log, flush=True)
            if step < 4 or not step % 10:
                print(f"rank {rank} [{step}/{steps}] loss {loss_value:.5f} grad {g:.4f} {elapsed:.1f}s", flush=True)
            if step % 40 == 0 or step == steps:
                snapshot = {k:p.detach().cpu().contiguous() for k,p in weights.items()}
                assert all(torch.isfinite(v).all() for v in snapshot.values())
                dest = run/"style.safetensors" if step == steps else ROOT/"tmp"/f"r{rank}_latest.safetensors"
                save_file(snapshot, str(dest), metadata={"rank":str(rank),"alpha":str(rank),
                    "step":str(step),"layout":"diffusers UNet named PEFT parameters, adapter style"})
    final_base = fingerprint(frozen)
    final_lora = fingerprint(weights.items())
    assert initial_base == final_base and initial_lora != final_lora
    assert fingerprint(load_ordered(dest,weights)) == final_lora
    summary = dict(**cfg, trainable=n, total=sum(p.numel() for p in net.parameters()),
             seconds=rows[-1]["elapsed"], lora_sha256=sha(dest), frozen_before=initial_base,
             frozen_after=final_base, adapter_before=initial_lora, adapter_after=final_lora,
             first40_loss=sum(r["loss"] for r in rows[:40])/len(rows[:40]),
             last40_loss=sum(r["loss"] for r in rows[-40:])/len(rows[-40:]),
             unique_paintings=len({r["row_idx"] for r in rows}),
             min_grad_norm=min(r["grad_norm"] for r in rows), max_grad_norm=max(r["grad_norm"] for r in rows))
    atomic_json(run/"summary.json", summary)
    print(f"Finished r={rank}: {summary['seconds']:.1f}s, {summary['lora_sha256']}",flush=True)


def load_ordered(p, params):
    saved=load_file(str(p))
    assert set(params)==set(saved)
    return [(k,saved[k]) for k in params]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--ranks", nargs="+",type=int,default=[4,16,8])
    parser.add_argument("--steps", type=int, default=240)
    args=parser.parse_args()
    dev=device()
    check_data()
    if not CACHE.exists():
        encode()
    with safe_open(str(CACHE), framework="pt") as f:
        assert f.metadata()["key"]==key(), "Rebuild the frozen encoder cache with encode_train.py"
    data=load_file(str(CACHE))
    torch.use_deterministic_algorithms(True, warn_only=True)
    atomic_json(OUT/"environment.json",dict(platform=platform.platform(),device=dev,
                torch=torch.__version__,python=platform.python_version(),
                pip=subprocess.check_output([sys.executable,"-m","pip","freeze"],text=True).splitlines()))
    for rank in args.ranks:
        train(rank,args.steps,dev,data)
        gc.collect()
        getattr(torch,dev).empty_cache()


if __name__=="__main__":
    main()
