"""IP-Adapter + identical ControlNet; explicit saved CPU noise, resumable records."""
import argparse
import hashlib
import json
import platform
import subprocess
import time
import cv2
import numpy as np
import torch
from PIL import Image
from diffusers import ControlNetModel, DDIMScheduler, StableDiffusionControlNetPipeline
from common import ROOT, check_data, read, sha, write

def edges(image, cfg):
    return cv2.Canny(cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY), cfg['canny_low'], cfg['canny_high'])

def sync(device):
    if device == 'mps': torch.mps.synchronize()
    if device == 'cuda': torch.cuda.synchronize()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=25)
    args = ap.parse_args()
    cfg, manifest = read('config.json'), check_data()
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    if device == 'cpu': raise RuntimeError('GPU required; select T4 in Colab or use Apple MPS')
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if device == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    models = ROOT/'models'
    control = ControlNetModel.from_pretrained(models/'controlnet', torch_dtype=torch.float16, variant='fp16', use_safetensors=True)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(models/'base', controlnet=control,
        torch_dtype=torch.float16, variant='fp16', use_safetensors=True)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.load_ip_adapter(str(models/'ip_adapter'), subfolder='models', weight_name=cfg['ip_weight'], image_encoder_folder='image_encoder')
    pipe.set_ip_adapter_scale(cfg['ip_scale'])
    pipe = pipe.to(device)
    pipe.enable_vae_slicing()
    # Keep IPAdapterAttnProcessor2_0: generic attention slicing would overwrite
    # the decoupled image-attention processor and break tuple conditioning.
    reference_row = next(r for r in manifest['style_images'] if r['split'] == 'reference' and r['artist'] == 'claude-monet')
    reference = Image.open(ROOT/'data'/reference_row['path']).convert('RGB')
    fingerprint_data = {'config': cfg, 'manifest_sha256': sha(ROOT/'data/manifest.json'), 'model_revisions': read('outputs/model_revisions.json')}
    fingerprint = hashlib.sha256(json.dumps(fingerprint_data,sort_keys=True).encode()).hexdigest()
    write('outputs/config_used.json',fingerprint_data)
    write('outputs/scheduler.json',dict(pipe.scheduler.config))
    write('outputs/environment.json',{'device':device,'platform':platform.platform(),'torch':torch.__version__,
        'gpu':torch.cuda.get_device_name() if device=='cuda' else 'Apple M4 Pro (MPS)',
        'dtype':'float16','determinism':'warn_only; cross-device bitwise equality not guaranteed',
        'pip_freeze':subprocess.check_output([__import__('sys').executable,'-m','pip','freeze'],text=True).splitlines()})
    path = ROOT/'outputs/records.json'
    records = read('outputs/records.json') if path.exists() else []
    assert all(r['fingerprint'] == fingerprint for r in records), 'Config/data changed; use a new output directory'
    noise_dir, image_dir = ROOT/'outputs/noise', ROOT/'outputs/images'
    noise_dir.mkdir(exist_ok=True); image_dir.mkdir(exist_ok=True)
    for seed in cfg['seeds']:
        noise_path = noise_dir/f'{seed}.npy'
        if not noise_path.exists():
            noise = torch.randn((1,4,64,64),generator=torch.Generator('cpu').manual_seed(seed),dtype=torch.float32).numpy()
            np.save(noise_path,noise)
    # Warm up kernels; this output is discarded, excluded from baseline and timing.
    first_image = Image.open(ROOT/'data'/manifest['photos'][0]['path']).convert('RGB')
    first_edge = Image.fromarray(np.repeat(edges(first_image,cfg)[...,None],3,axis=2))
    pipe(prompt='a painting', image=first_edge, ip_adapter_image=reference, num_inference_steps=2,
         latents=torch.from_numpy(np.load(noise_dir/f"{cfg['seeds'][0]}.npy")).to(device,dtype=torch.float16), output_type='latent')
    sync(device)
    for photo in manifest['photos'][:args.limit]:
        image = Image.open(ROOT/'data'/photo['path']).convert('RGB')
        edge_array = edges(image,cfg)
        edge_path = ROOT/'outputs/canny'/f"{photo['image_id']:012d}.png"
        edge_path.parent.mkdir(exist_ok=True)
        Image.fromarray(edge_array).save(edge_path)
        condition = Image.fromarray(np.repeat(edge_array[...,None],3,axis=2))
        for seed in cfg['seeds']:
            if any(r['image_id']==photo['image_id'] and r['seed']==seed for r in records): continue
            noise_path = noise_dir/f'{seed}.npy'
            latent = torch.from_numpy(np.load(noise_path)).to(device,dtype=torch.float16)
            prompt = photo['caption'] + cfg['style_prompt']
            if device=='cuda': torch.cuda.reset_peak_memory_stats()
            sync(device); start = time.perf_counter()
            with torch.inference_mode():
                result = pipe(prompt=prompt, negative_prompt=cfg['negative_prompt'], image=condition,
                    ip_adapter_image=reference, latents=latent.clone(), width=cfg['size'], height=cfg['size'],
                    num_inference_steps=cfg['steps'], guidance_scale=cfg['cfg'], eta=cfg['eta'],
                    controlnet_conditioning_scale=cfg['control_scale'], control_guidance_start=0., control_guidance_end=1.)
            sync(device); elapsed = time.perf_counter()-start
            output = image_dir/f"{photo['image_id']:012d}_{seed}.png"
            result.images[0].save(output)
            record = {'image_id':photo['image_id'],'split':photo['split'],'seed':seed,'prompt':prompt,
                'output':str(output.relative_to(ROOT)), 'output_sha256':sha(output), 'noise_sha256':sha(noise_path),
                'reference_sha256':reference_row['sha256'],'seconds':elapsed,'fingerprint':fingerprint,
                'nsfw_detected':bool(result.nsfw_content_detected[0]) if result.nsfw_content_detected is not None else None}
            if device=='cuda': record['peak_gpu_allocated_gib']=torch.cuda.max_memory_allocated()/2**30
            if device=='mps': record['mps_driver_allocated_at_end_gib']=torch.mps.driver_allocated_memory()/2**30
            records.append(record)
            write('outputs/records.json',records)
            print(json.dumps(record,ensure_ascii=False),flush=True)
    print('COMPLETE',len(records),flush=True)

if __name__ == '__main__': main()
