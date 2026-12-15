"""Low-cost paired denoising diagnostic on five unseen WikiArt development paintings."""
import json
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from transformers import CLIPTextModel, CLIPTokenizer
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from safetensors.torch import load_file
from common import ROOT, read, sha
from final_core import OUT, BASE, DTYPE, STYLE, device, attach, atomic_json

CAPTIONS={178:"a figure with a hat standing beside barrels",182:"white flowers on dark branches",
          185:"two figures sitting in an orchard in bloom",186:"a seated figure by a cliff over the sea",
          188:"a woman working on a hat"}
TIMES=[100,400,700,900]


@torch.no_grad()
def examples(dev):
    paints=[r for r in read("data/manifest.json")["style_images"] if r["split"]=="dev"]
    assert set(CAPTIONS)=={r["row_idx"] for r in paints}
    vae=AutoencoderKL.from_pretrained(BASE/"vae",variant="fp16",torch_dtype=torch.float32,
            use_safetensors=True).eval().to(dev)
    enc=CLIPTextModel.from_pretrained(BASE/"text_encoder",variant="fp16",
            torch_dtype=DTYPE,use_safetensors=True).eval().to(dev)
    tok=CLIPTokenizer.from_pretrained(BASE/"tokenizer")
    sched=DDPMScheduler.from_pretrained(BASE/"scheduler")
    rnd=torch.Generator("cpu").manual_seed(31415)
    tasks=[]
    for row in paints:
        img=Image.open(ROOT/"data"/row["path"]).convert("RGB")
        x=torch.from_numpy(np.asarray(img,dtype=np.float32)/127.5-1).permute(2,0,1)[None]
        z=vae.encode(x.to(dev)).latent_dist.mean.cpu()*vae.config.scaling_factor
        idx=row["row_idx"]
        text=CAPTIONS[idx]+STYLE
        ids=tok(text,padding="max_length",max_length=77,truncation=True,return_tensors="pt").input_ids
        emb=enc(ids.to(dev)).last_hidden_state
        for t in TIMES:
            eps=torch.randn(z.shape,generator=rnd)
            xt=sched.add_noise(z,eps,torch.tensor([t]))
            tasks.append((idx,t,xt.to(dev,dtype=DTYPE),emb,eps.to(dev)))
    return tasks


@torch.no_grad()
def main():
    dev=device()
    tasks=examples(dev)
    results=[]
    for rank in (0,4,8,16):
        net=UNet2DConditionModel.from_pretrained(BASE/"unet",variant="fp16",torch_dtype=DTYPE,
                                                use_safetensors=True)
        if rank:
            run=OUT/f"training/r{rank}"
            assert sha(run/"style.safetensors")==read(run/"summary.json")["lora_sha256"]
            params=attach(net,rank)
            saved=load_file(str(run/"style.safetensors"))
            assert set(saved)==set(params)
            for k,v in params.items():
                v.copy_(saved[k].to(v.dtype))
        net.eval().to(dev,dtype=DTYPE)
        for idx,t,xt,emb,target in tasks:
            pred=net(xt,torch.tensor([t],device=dev),encoder_hidden_states=emb).sample
            loss=F.mse_loss(pred.float(),target).item()
            results.append(dict(rank=rank,row_idx=idx,t=t,loss=loss))
        print(rank, sum(r["loss"] for r in results if r["rank"]==rank)/len(tasks),flush=True)
        del net
    atomic_json(OUT/"validation_probe.json",dict(seed=31415,timesteps=TIMES,scale=1.,
                                                captions=CAPTIONS,results=results))


if __name__=="__main__":
    main()
