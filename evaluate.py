"""Edge F1 (2px tolerance) and cosine similarity of DINO ViT-S/16 CLS."""
import csv
import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel
from baseline import edges
from common import ROOT, check_data, read, sha, write

def edge_f1(a,b,radius=2):
    a,b = a>0,b>0
    if not a.any() or not b.any(): return float(not a.any() and not b.any())
    kernel = np.ones((2*radius+1,2*radius+1),np.uint8)
    precision = (b & (cv2.dilate(a.astype(np.uint8),kernel)>0)).sum()/b.sum()
    recall = (a & (cv2.dilate(b.astype(np.uint8),kernel)>0)).sum()/a.sum()
    return float(2*precision*recall/(precision+recall)) if precision+recall else 0.

def bootstrap(values):
    arr=np.array(values,dtype=float)
    rng=np.random.default_rng(42)
    means=arr[rng.integers(0,len(arr),size=(2000,len(arr)))].mean(axis=1)
    return [float(x) for x in np.quantile(means,[.025,.975])]

def main():
    cfg,manifest,records=read('config.json'),check_data(),read('outputs/records.json')
    processor=AutoImageProcessor.from_pretrained(ROOT/'models/dino',use_fast=False)
    # DINO checkpoint has no trained pooler; use CLS directly, without adding one.
    model=AutoModel.from_pretrained(ROOT/'models/dino',use_safetensors=False,add_pooling_layer=False).eval()
    def feature(image):
        with torch.inference_mode():
            v=model(**processor(images=image,return_tensors='pt')).last_hidden_state[:,0].float()
        return torch.nn.functional.normalize(v,dim=-1)[0]
    photos={p['image_id']:p for p in manifest['photos']}
    metrics=[]
    for r in records:
        assert sha(ROOT/r['output'])==r['output_sha256']
        source=Image.open(ROOT/'data'/photos[r['image_id']]['path']).convert('RGB')
        generated=Image.open(ROOT/r['output']).convert('RGB')
        a,b=feature(source),feature(generated)
        row={'image_id':r['image_id'],'split':r['split'],'seed':r['seed'],
             'edge_f1':edge_f1(edges(source,cfg),edges(generated,cfg)),
             'dino_cosine':float(a@b),'seconds':r['seconds'],'nsfw_detected':r['nsfw_detected']}
        metrics.append(row)
        print(row,flush=True)
    write('outputs/metrics.json',metrics)
    with (ROOT/'outputs/metrics.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(metrics[0]),lineterminator='\n');writer.writeheader();writer.writerows(metrics)
    summary={}
    for split in ['dev','test']:
        subset=[r for r in metrics if r['split']==split]
        if not subset: continue
        summary[split]={'n_outputs':len(subset),'n_photos':len(set(r['image_id'] for r in subset)),
                        'safety_filtered_outputs':sum(bool(r['nsfw_detected']) for r in subset)}
        for key in ['edge_f1','dino_cosine','seconds']:
            # Resample photos, never count multiple seeds as independent photos.
            ids=sorted(set(r['image_id'] for r in subset))
            means=[np.mean([r[key] for r in subset if r['image_id']==i]) for i in ids]
            summary[split][key]={'mean':float(np.mean(means)),'std_between_photos':float(np.std(means,ddof=1)) if len(means)>1 else 0.,
                'ci95_photo_bootstrap':bootstrap(means)}
    write('outputs/summary.json',summary)
    print(summary,flush=True)

if __name__=='__main__': main()
