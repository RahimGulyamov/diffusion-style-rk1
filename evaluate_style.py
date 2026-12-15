"""Recalculate Edge F1 and DINO, retain filtered outputs, aggregate strictly paired differences."""
import argparse
import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
import cv2
from PIL import Image
from transformers import AutoImageProcessor, AutoModel
from common import ROOT, read, sha, check_data
from baseline import edges
from evaluate import edge_f1
from final_core import CFG, OUT, atomic_json
from final_protocol import ARMS, DEV, TEST, MAIN, PHOTOS, SEED_IDS, EXTRA_SEEDS, matrix

RUNS=OUT/"runs"
EXPECTED=[j for b in ("dev","test","seeds") for j in matrix(b)]
PHOTO={r["image_id"]:r for r in PHOTOS}


def job_id(r):
    return r["arm"]["tag"],r["image_id"],r["seed"]


def load_runs():
    return {job_id(row):row for f in RUNS.glob("*/*.json") for row in [read(f)]}


class Score:
    def __init__(self):
        torch.set_num_threads(3)
        self.processor=AutoImageProcessor.from_pretrained(ROOT/"models/dino",use_fast=False)
        self.model=AutoModel.from_pretrained(ROOT/"models/dino",use_safetensors=False,
                                             add_pooling_layer=False).eval()
        self.features={}

    @torch.inference_mode()
    def cls(self,image):
        inputs=self.processor(images=image,return_tensors="pt")
        descriptor=self.model(**inputs).last_hidden_state[:,0].float()
        return torch.nn.functional.normalize(descriptor,dim=-1)[0]

    def original(self,i):
        if i not in self.features:
            src=Image.open(ROOT/"data"/PHOTO[i]["path"]).convert("RGB")
            self.features[i]=(edges(src,CFG),self.cls(src))
        return self.features[i]

    def measure(self,row):
        tag,i,s=job_id(row)
        orig,vector=self.original(i)
        path=ROOT/row["output"]
        assert sha(path)==row["output_sha256"]
        y=Image.open(path).convert("RGB")
        gen=edges(y,CFG)
        assert np.array_equal(orig,np.asarray(Image.open(ROOT/"outputs/canny"/f"{i:012d}.png")))
        score=float(vector@self.cls(y))
        overlap=edge_f1(orig,gen)
        assert np.isfinite(score) and 0<=overlap<=1
        return dict(tag=tag,image_id=i,split=PHOTO[i]["split"],seed=s,edge_f1=overlap,dino_cosine=score,
                    seconds=row["seconds"],filtered=row["nsfw_detected"],
                    output_sha256=row["output_sha256"])


def paired(rows,a,b,ids,seeds=(17,),field="dino_cosine",valid_only=False):
    """Resample photographs rather than treating multiple seeds as independent."""
    by_id=[]
    for i in ids:
        vals=[]
        for s in seeds:
            x,y=rows[a,i,s],rows[b,i,s]
            if valid_only and (x["filtered"] or y["filtered"]):
                continue
            vals.append(x[field]-y[field])
        if vals:
            by_id.append(float(np.mean(vals)))
    d=np.array(by_id)
    rng=np.random.default_rng(42)
    boot=d[rng.integers(0,len(d),size=(2000,len(d)))].mean(axis=1)
    return dict(n=len(d),mean=float(d.mean()),wins=int((d>0).sum()),
                ci95=[float(x) for x in np.quantile(boot,[.025,.975])])


def group(values):
    return dict(n=len(values),filtered=sum(x["filtered"] for x in values),
                **{k:float(np.mean([x[k] for x in values])) for k in ("edge_f1","dino_cosine","seconds")},
                median_seconds=float(np.median([x["seconds"] for x in values])))


def summarize(rows):
    dev={tag:group([rows[tag,i,17] for i in DEV]) for tag in ARMS}
    test={tag:group([rows[tag,i,17] for i in TEST]) for tag in MAIN}
    comparisons=[("r8_08","ip_06"),("r8_08","control"),("ip_06","control"),
                 ("r8_up","r8_08"),("ip_up","ip_06"),("r8_up","ip_up")]
    pairs={}
    for a,b in comparisons:
        pairs[a+"-minus-"+b]={}
        for field in ("edge_f1","dino_cosine"):
            pairs[a+"-minus-"+b][field]={mode:paired(rows,a,b,TEST,field=field,valid_only=(mode=="joint_valid"))
                for mode in ["all","joint_valid"]}
    small={}
    for seed in (17,*EXTRA_SEEDS):
        small[str(seed)]={tag:group([rows[tag,i,seed] for i in SEED_IDS]) for tag in ("ip_06","r8_08")}
    sensitivity={field:paired(rows,"r8_08","ip_06",SEED_IDS,(17,*EXTRA_SEEDS),field)
                 for field in ("edge_f1","dino_cosine")}
    prev={r["image_id"]:r for r in read("outputs/records.json")}
    old_match=sum(rows["ip_06",i,17]["output_sha256"]==prev[i]["output_sha256"] for i in TEST+DEV)
    return dict(dev=dev,test=test,differences=pairs,seed_groups=small,seed_paired=sensitivity,
                stage1_exact_png_matches=old_match, total=len(rows),
                total_seconds=sum(r["seconds"] for r in rows.values()),
                filtered=sum(r["filtered"] for r in rows.values()))


def export(rows):
    values=[rows[j] for j in EXPECTED if j in rows]
    atomic_json(OUT/"metrics.json",values)
    if values:
        with (OUT/"metrics.csv").open("w",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(values[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(values)
    if set(rows)==set(EXPECTED):
        summary=summarize(rows)
        atomic_json(OUT/"summary.json",summary)
        print(json.dumps(summary["test"],indent=2),flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--follow",action="store_true",help="Evaluate each new JSON as the GPU finishes")
    ap.add_argument("--resume",action="store_true",help="Reuse already scored PNGs by hash")
    args=ap.parse_args()
    check_data()
    rows={}
    if args.resume and (OUT/"metrics.json").exists():
        rows={(r["tag"],r["image_id"],r["seed"]):r for r in read(OUT/"metrics.json")}
    model=Score()
    while True:
        records=load_runs()
        assert set(records)<=set(EXPECTED)
        changed=False
        for j in EXPECTED:
            if j not in records:
                continue
            r=records[j]
            if j in rows and rows[j]["output_sha256"]==r["output_sha256"]:
                continue
            rows[j]=model.measure(r)
            changed=True
            print(len(rows),j,round(rows[j]["edge_f1"],3),round(rows[j]["dino_cosine"],3),flush=True)
        if changed or not args.follow:
            export(rows)
        if set(records)==set(EXPECTED):
            break
        if not args.follow:
            raise SystemExit(f"Missing {len(EXPECTED)-len(records)} runs")
        time.sleep(8)


if __name__=="__main__":
    main()
