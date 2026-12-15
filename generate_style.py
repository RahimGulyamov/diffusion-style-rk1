"""Generate paired results or one live pair. Output directories are immutable per configuration."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from PIL import Image
from diffusers import ControlNetModel, DDIMScheduler, StableDiffusionControlNetPipeline
from peft.tuners.lora.layer import LoraLayer
from safetensors.torch import load_file
from common import ROOT, read, sha, check_data
from final_core import BASE, CFG, OUT, DTYPE, sync, device, attach, atomic_json
from final_protocol import ARMS, PHOTOS, matrix

MODELS=ROOT/"models"
REF=next(r for r in read("data/manifest.json")["style_images"] if r["row_idx"]==198)
INPUTS={r["image_id"]:r for r in PHOTOS}
OLD={r["image_id"]:r for r in read("outputs/records.json")}
MANIFEST_HASH=sha(ROOT/"data/manifest.json")


def checkpoint(rank):
    return OUT/"training"/f"r{rank}"/"style.safetensors"


def noise_path(seed):
    if seed==17:
        return ROOT/"outputs/noise/17.npy"
    return OUT/"noise"/f"{seed}.npy"


def sample_path(folder,tag,i,s):
    return folder/tag/f"{i:012d}_{s}.json"


def prepare_noise(seed):
    path=noise_path(seed)
    expected=torch.randn((1,4,64,64),generator=torch.Generator("cpu").manual_seed(seed)).numpy()
    if not path.exists():
        path.parent.mkdir(exist_ok=True,parents=True)
        np.save(path,expected)
    a=np.load(path,allow_pickle=False)
    assert np.array_equal(a,expected)
    return torch.from_numpy(a)


def load_net(method,rank,dev):
    cn=ControlNetModel.from_pretrained(MODELS/"controlnet",variant="fp16",torch_dtype=DTYPE,
                                       use_safetensors=True)
    pipe=StableDiffusionControlNetPipeline.from_pretrained(BASE,controlnet=cn,torch_dtype=DTYPE,
                                                          variant="fp16",use_safetensors=True)
    pipe.scheduler=DDIMScheduler.from_config(pipe.scheduler.config)
    if method=="ip":
        pipe.load_ip_adapter(str(MODELS/"ip_adapter"),subfolder="models",
                             weight_name=CFG["ip_weight"],image_encoder_folder="image_encoder")
    elif method=="lora":
        summary=read(OUT/"training"/f"r{rank}"/"summary.json")
        file=checkpoint(rank)
        assert sha(file)==summary["lora_sha256"] and summary["rank"]==rank
        params=attach(pipe.unet,rank)
        saved=load_file(str(file))
        assert set(params)==set(saved)
        with torch.no_grad():
            for k,v in params.items():
                assert v.shape==saved[k].shape
                v.copy_(saved[k].to(v.dtype))
        pipe.unet.requires_grad_(False)
        pipe.unet.to(dtype=DTYPE)
    elif method!="control":
        raise ValueError(method)
    pipe=pipe.to(dev)
    pipe.unet.eval()
    pipe.enable_vae_slicing()
    pipe.set_progress_bar_config(disable=True)
    return pipe


class WeightPlan:
    """Set the first weight before denoising and advance one position after each step."""
    def __init__(self, pipe, arm, steps):
        self.pipe,self.arm=pipe,arm
        self.values=arm.scales(steps)
        self.used=[]
        self.ts=[]
        self.loras=[m for m in pipe.unet.modules() if isinstance(m,LoraLayer)]
        self.ips=[m for m in pipe.unet.attn_processors.values() if hasattr(m,"to_k_ip")]
        assert bool(self.loras)==(arm.method=="lora")
        assert bool(self.ips)==(arm.method=="ip")
        assert not self.loras or all(m.active_adapters==["style"] for m in self.loras)
        self.set_value(0)

    def set_value(self,k):
        value=self.values[k]
        if self.ips:
            self.pipe.set_ip_adapter_scale(value)
        for layer in self.loras:
            layer.set_scale("style",value)

    def before_unet(self,module,inputs):
        # Verify the effective weight in every adapter layer at the time UNet is called.
        actual=[float(layer.scaling["style"]) for layer in self.loras]
        actual.extend(float(layer.scale[0]) for layer in self.ips)
        expected=self.values[len(self.used)]
        assert all(abs(a-expected)<1e-6 for a in actual)
        self.used.append(actual[0] if actual else 0.)

    def next_step(self,pipe,k,t,kwargs):
        assert len(self.used)==k+1
        self.ts.append(int(t.item()))
        if k+1<len(self.values) and self.arm.mode!="flat":
            self.set_value(k+1)
        return kwargs


def conditions(i,s):
    photo=INPUTS[i]
    row=OLD[i]
    prompt=photo["caption"]+CFG["style_prompt"]
    assert prompt==row["prompt"]
    path=ROOT/"outputs/canny"/f"{i:012d}.png"
    noise=prepare_noise(s)
    if s==17:
        assert sha(noise_path(s))==row["noise_sha256"]
    return prompt,Image.open(path).convert("RGB"),noise,dict(
        image_id=i,seed=s,split=photo["split"],prompt=prompt,source_sha256=photo["sha256"],
        canny_sha256=sha(path),noise_sha256=sha(noise_path(s)),manifest_sha256=MANIFEST_HASH,
        config_sha256=sha(ROOT/"config.json"),revisions_sha256=sha(ROOT/"outputs/model_revisions.json"))


def generate(pipe,arm,i,s,dev,folder,steps=30,warm=False):
    prompt,edges,noise,common=conditions(i,s)
    kwargs={}
    if arm.method=="ip":
        kwargs["ip_adapter_image"]=Image.open(ROOT/"data"/REF["path"]).convert("RGB")
    plan=WeightPlan(pipe,arm,steps)
    hook=pipe.unet.register_forward_pre_hook(plan.before_unet)
    latents=noise.to(dev,dtype=DTYPE).clone()
    sync(dev)
    start=time.perf_counter()
    try:
        with torch.inference_mode():
            out=pipe(prompt=prompt,negative_prompt=CFG["negative_prompt"],image=edges,latents=latents,
                     height=CFG["size"],width=CFG["size"],num_inference_steps=steps,
                     guidance_scale=CFG["cfg"],eta=CFG["eta"],controlnet_conditioning_scale=CFG["control_scale"],
                     control_guidance_start=0.,control_guidance_end=1.,
                     callback_on_step_end=plan.next_step,output_type="latent" if warm else "pil",**kwargs)
        sync(dev)
        elapsed=time.perf_counter()-start
    finally:
        hook.remove()
    if warm:
        return
    assert len(plan.used)==steps and len(plan.ts)==steps
    path=sample_path(folder,arm.tag,i,s)
    path.parent.mkdir(exist_ok=True,parents=True)
    png=path.with_suffix(".png")
    im=out.images[0]
    assert im.size==(512,512) and out.nsfw_content_detected is not None
    flagged=bool(out.nsfw_content_detected[0])
    assert flagged or np.asarray(im).std()>1, "Unexpected black or constant output"
    im.save(png)
    row=dict(**common, arm=arm.spec(),seconds=elapsed,steps=steps,scales=plan.used,
             timesteps=plan.ts,nsfw_detected=flagged,output=str(png.relative_to(ROOT)),output_sha256=sha(png),
             device=dev,origin="stage2",adapter_sha256=sha(checkpoint(arm.rank)) if arm.rank else None,
             reference_sha256=REF["sha256"] if arm.method=="ip" else None,
             mps_driver_at_end_gib=torch.mps.driver_allocated_memory()/2**30 if dev=="mps" else None)
    atomic_json(path,row)
    print(f"{arm.tag:8} COCO {i:6} s={s} {elapsed:.2f}s filtered={flagged}",flush=True)
    return row


def validate_design():
    check_data()
    prior=read("outputs/config_used.json")
    assert prior["config"]==CFG and prior["manifest_sha256"]==MANIFEST_HASH
    assert prior["model_revisions"]==read("outputs/model_revisions.json")
    assert all(OLD[i]["reference_sha256"]==REF["sha256"] for i in INPUTS)
    assert REF["split"]=="reference" and REF["artist"]=="claude-monet"
    assert CFG["scheduler"]=="DDIM" and CFG["steps"]==30
    for arm in ARMS.values():
        assert abs(sum(arm.scales())/30-arm.mean)<1e-9


def run(jobs,folder,dev,steps=30,replace=False):
    validate_design()
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True,warn_only=True)
    if dev=="cuda":
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.benchmark=False
    queue=[]
    for tag,i,s in dict.fromkeys(jobs):
        path=sample_path(folder,tag,i,s)
        if path.exists() and not replace:
            saved=read(path)
            assert saved["arm"]==ARMS[tag].spec() and saved["steps"]==steps
            assert saved["output_sha256"]==sha(ROOT/saved["output"])
            assert all(saved[k]==v for k,v in conditions(i,s)[3].items())
            if ARMS[tag].rank:
                assert saved["adapter_sha256"]==sha(checkpoint(ARMS[tag].rank))
            continue
        queue.append((tag,i,s))
    print("Pending:",len(queue),flush=True)
    current=None
    pipe=None
    for tag,i,s in queue:
        arm=ARMS[tag]
        network=arm.method,arm.rank
        if current!=network:
            del pipe
            gc.collect()
            getattr(torch,dev).empty_cache()
            pipe=load_net(*network,dev)
            current=network
            generate(pipe,arm,i,s,dev,folder,steps=2,warm=True)
        generate(pipe,arm,i,s,dev,folder,steps=steps)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--blocks",nargs="+",choices=["dev","test","seeds"],default=["dev","test","seeds"])
    ap.add_argument("--arms",nargs="+",choices=sorted(ARMS))
    ap.add_argument("--photo",type=int,choices=sorted(INPUTS))
    ap.add_argument("--demo",action="store_true",help="Generate fresh files under tmp/live")
    ap.add_argument("--steps",type=int,default=30,help="Only configurable in demo mode")
    args=ap.parse_args()
    if args.demo:
        todo=[(tag,args.photo or 303818,17) for tag in (args.arms or ["ip_06","r8_08"])]
        run(todo,ROOT/"tmp/live",device(),steps=args.steps,replace=True)
    else:
        if args.steps!=30 or args.photo:
            ap.error("Use --demo for a different number of steps or a single photo.")
        todo=[j for b in args.blocks for j in matrix(b) if not args.arms or j[0] in args.arms]
        order=["ip_06","r8_08","control","r8_up","ip_up","r4_08","r16_08","ip_03","ip_09",
               "ip_down","r8_down","r8_04","r8_12","r4_04","r4_12","r16_04","r16_12"]
        todo.sort(key=lambda j: order.index(j[0]))
        run(todo,OUT/"runs",device())
