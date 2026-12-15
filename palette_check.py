"""Exploratory colour diagnostic. This does not define the main visual style score."""
from pathlib import Path
import csv
import itertools
from statistics import mean
import cv2
import numpy as np
from PIL import Image
from common import check_data,ROOT,read,sha,write
from final_protocol import TEST

TAGS=("control","r8_08","ip_06")
OUT=ROOT/"final"


def colour_histogram(path):
    """Normalized joint 16 x 16 histogram of a* and b*. Ignore lightness and position."""
    im=np.array(Image.open(path).convert('RGB'))
    ab=cv2.cvtColor(im,cv2.COLOR_RGB2LAB)[:,:,1:].astype(np.int32)//16
    hist=np.bincount((ab[:,:,0]*16+ab[:,:,1]).ravel(),minlength=256)
    return hist/hist.sum()


def hellinger(p,q):
    return float(np.linalg.norm(np.sqrt(p)-np.sqrt(q))/np.sqrt(2))


def main():
    ref={r["row_idx"]:colour_histogram(ROOT/"data"/r["path"])
         for r in check_data()["style_images"] if r["split"]=="reference"}
    assert len(ref)==5 and 198 in ref
    rows=[]
    for i in TEST:
        rec={tag:read(OUT/"runs"/tag/f"{i:012d}_17.json") for tag in TAGS}
        if any(row["nsfw_detected"] for row in rec.values()):
            continue
        for tag,r in rec.items():
            assert sha(ROOT/r["output"])==r["output_sha256"]
            p=colour_histogram(ROOT/r["output"])
            dist={str(idx):hellinger(p,q) for idx,q in ref.items()}
            assert all(0<=x<=1 for x in dist.values())
            rows.append(dict(tag=tag,image_id=i,seed=17,**dist,
                             reference=dist["198"],
                             other_four=mean(d for k,d in dist.items() if k!="198")))
    stats={}
    for tag in TAGS:
        v=[r for r in rows if r["tag"]==tag]
        stats[tag]=dict(n=len(v),**{k:mean(r[k] for r in v) for k in ("reference","other_four")},
                        closest_is_198=sum(r["198"]==min(r[str(idx)] for idx in ref) for r in v))
    dest=OUT/"palette.csv"
    with dest.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    write(OUT/"palette.json",dict(method="Hellinger distance of 16x16 OpenCV Lab uint8 a,b histograms. Compare to each reference separately. All methods unfiltered, seed=17.",stats=stats))
    print(stats)


if __name__=="__main__":
    main()
