"""Download only needed safetensors variants; pin HF commit SHAs before use."""
import concurrent.futures
import json
import os
import urllib.request
from pathlib import Path
from common import ROOT, read, write

def api(url):
    with urllib.request.urlopen(url, timeout=120) as r:
        return json.load(r)

def main():
    cfg = read('config.json')
    lock_path = ROOT/'outputs/model_revisions.json'
    lock = read('outputs/model_revisions.json') if lock_path.exists() else {}
    jobs = []
    for key in ('base', 'controlnet', 'ip_adapter', 'dino'):
        repo = cfg[key]
        info = api(f'https://huggingface.co/api/models/{repo}')
        revision = lock.setdefault(repo, info['sha'])
        info = api(f'https://huggingface.co/api/models/{repo}/revision/{revision}')
        for item in info['siblings']:
            f = item['rfilename']
            wanted = False
            if key == 'base':
                wanted = (f.endswith('.json') or f.endswith('merges.txt') or f.endswith('.fp16.safetensors') or f.startswith('LICENSE'))
            elif key == 'controlnet':
                wanted = f in ['config.json','diffusion_pytorch_model.fp16.safetensors'] or f.startswith('LICENSE')
            elif key == 'ip_adapter':
                wanted = f in ['models/'+cfg['ip_weight'], 'models/image_encoder/config.json', 'models/image_encoder/model.safetensors'] or f.startswith('LICENSE')
            else:
                wanted = f in ['config.json','preprocessor_config.json','model.safetensors','pytorch_model.bin']
                # DINO model predates safetensors; only weights from official facebook repo.
            if wanted:
                target = ROOT/'models'/key/f
                url = f'https://huggingface.co/{repo}/resolve/{revision}/{f}'
                jobs.append((url,target))
    write('outputs/model_revisions.json', lock)
    def download(job):
        url,target = job
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            return
        print('Downloading',target.relative_to(ROOT),flush=True)
        temp = target.with_name(target.name+'.part')
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout=180) as response, temp.open('wb') as out:
                    while chunk := response.read(2**20):
                        out.write(chunk)
                os.replace(temp,target)
                print('Saved',target.relative_to(ROOT),target.stat().st_size,flush=True)
                return
            except Exception:
                if attempt == 3:
                    raise
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(download,jobs))

if __name__ == '__main__':
    main()
