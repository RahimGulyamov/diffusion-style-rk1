"""Build anonymous visual panels. No method labels or metrics appear on the review sheet."""
import argparse
import hashlib
import json
import random
import csv
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from common import ROOT, read, sha
from final_protocol import TEST, DEV, MAIN, ARMS, PHOTOS

OUT=ROOT/"final"
PANEL=ROOT/"tmp"/"review"
PAINTS=[r for r in read("data/manifest.json")["style_images"] if r["split"]=="reference"]
PHOTO={r["image_id"]:r for r in PHOTOS}
COLUMNS="ABCDEFGHIJKLMNOPQ"


def block(name):
    if name=="test":
        return TEST,MAIN
    if name=="dev":
        return DEV,list(ARMS)
    raise ValueError(name)


def order(name,i):
    """Reproducible shuffle. Keep pairing separate until individual scores are recorded."""
    tags=list(block(name)[1])
    rng=random.Random(f"review-2026-12-15-{name}-{i}")
    rng.shuffle(tags)
    return tags


def panel(name,i):
    tags=order(name,i)
    width=295 if name=="test" else 235
    cols=5 if name=="test" else 6
    count=(len(tags)+cols-1)//cols
    gap=7
    w=cols*(width+gap)+gap
    ref=(w-7*gap)//6
    image=Image.new("RGB",(w,ref+count*(width+33)+49),"#F8F6F1")
    draw=ImageDraw.Draw(image)
    font=ImageFont.load_default(size=17)
    def place(p,x,y,size,label):
        im=Image.open(p).convert("RGB").resize((size,size),Image.Resampling.LANCZOS)
        image.paste(im,(x,y))
        draw.text((x+1,y+size+3),label,font=font,fill="#152E37")
    place(ROOT/"data"/PHOTO[i]["path"],gap,gap,ref,f"COCO {i}")
    for j,r in enumerate(PAINTS,1):
        place(ROOT/"data"/r["path"],gap+j*(ref+gap),gap,ref,"Style "+str(j))
    for j,tag in enumerate(tags):
        p=OUT/"runs"/tag/f"{i:012d}_17.png"
        place(p,gap+(j%cols)*(width+gap),ref+40+(j//cols)*(width+33),width,COLUMNS[j])
    PANEL.mkdir(parents=True,exist_ok=True)
    image.save(PANEL/f"{name}_{i}.jpg",quality=94)


def decode():
    responses=read(OUT/"visual_anonymous.json")
    result=[]
    for name in ("dev","test"):
        ids,tags=block(name)
        assert {int(i) for i in responses[name]}==set(ids)
        for i in ids:
            scores=responses[name][str(i)]
            assert len(scores)==len(tags)
            for j,(tag,score) in enumerate(zip(order(name,i),scores)):
                assert type(score) is int and 1<=score<=5
                record=read(OUT/"runs"/tag/f"{i:012d}_17.json")
                if record["nsfw_detected"]:
                    assert score==1
                result.append(dict(split=name,image_id=i,seed=17,position=COLUMNS[j],
                    tag=tag,score=score,filtered=record["nsfw_detected"],
                    sha256=record["output_sha256"]))
    with (OUT/"visual.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(result[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)
    print(len(result),"visual ratings decoded")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["dev","test","decode"])
    args=parser.parse_args()
    if args.action=="decode":
        decode()
    else:
        for i in block(args.action)[0]:
            panel(args.action,i)
