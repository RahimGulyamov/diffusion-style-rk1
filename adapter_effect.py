"""Quantify the size (not quality) of a style adapter's change versus text and ControlNet alone."""
import argparse
import csv
from pathlib import Path
from statistics import mean,median
import numpy as np
from PIL import Image
from common import ROOT,read,sha,write
from final_protocol import TEST,DEV,ARMS,MAIN

OUT=ROOT/"final"


def load(tag,i):
    p=OUT/"runs"/tag/f"{i:012d}_17.json"
    row=read(p)
    if row["nsfw_detected"]:
        return row,None
    assert row["output_sha256"]==sha(ROOT/row["output"])
    img=Image.open(ROOT/row["output"]).convert("RGB")
    return row,np.array(img,dtype=np.int16)


def calculate(ids,tags,split):
    data=[]
    for i in ids:
        ref,im=load("control",i)
        for tag in tags:
            if tag=="control":
                continue
            other,img=load(tag,i)
            assert all(ref[k]==other[k] for k in ["image_id","seed","prompt","source_sha256",
                "canny_sha256","noise_sha256","config_sha256","timesteps","steps"])
            if img is None or im is None:
                continue
            delta=np.abs(im-img)
            data.append(dict(image_id=i,tag=tag,split=split,rgb_mae_255=float(delta.mean()),
                             output_sha256=other["output_sha256"],control_sha256=ref["output_sha256"]))
    return data


def aggregate(rows):
    ans={}
    for tag in sorted({r["tag"] for r in rows}):
        sub=[r for r in rows if r["tag"]==tag]
        vals=[r["rgb_mae_255"] for r in sub]
        ans[tag]=dict(n=len(vals),mean=mean(vals),median=median(vals),min=min(vals),max=max(vals))
    return ans


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--main-pair",action="store_true",help="Only inspect central test pair without writing files")
    args=p.parse_args()
    if args.main_pair:
        test=calculate(TEST,["r8_08","ip_06"],"test")
        print(aggregate(test))
        return
    test=calculate(TEST,MAIN,"test")
    dev=calculate(DEV,list(ARMS),"dev")
    # Compare both methods on a common subset, excluding all three kinds of filter responses.
    intersection=set.intersection(*[{r["image_id"] for r in test if r["tag"]==tag} for tag in ["r8_08","ip_06"]])
    both=[r for r in test if r["tag"] in ["r8_08","ip_06"] and r["image_id"] in intersection]
    out=dict(description="Mean absolute RGB change on 0-255, versus text plus ControlNet. Seed 17 only. Exclude filtered pairs.",
             test=aggregate(test),dev=aggregate(dev),test_joint=aggregate(both),common_ids=sorted(intersection))
    fields=list(test[0])
    with (OUT/"adapter_effect.csv").open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=fields,lineterminator="\n")
        writer.writeheader()
        writer.writerows(test+dev)
    write(OUT/"adapter_effect.json",out)
    print(out["test_joint"])


if __name__=="__main__":
    main()
