"""Build a single-file offline comparison for the defence. Only the local copy contains input photos."""
import argparse
import base64
import csv
import io
import json
import subprocess
import sys
from pathlib import Path
from PIL import Image
from common import ROOT, read, sha, check_data
from final_protocol import ARMS, DEV, TEST, PHOTOS, MAIN, SEED_IDS

HERE=ROOT/"final"
PH={r["image_id"]:r for r in PHOTOS}
NAMES={303818:"Автобус и поворот",331352:"Тесное помещение",226111:"Запрещающий знак",
       456496:"Париж и голуби",58636:"Уличный указатель",565778:"Поезд на станции",
       297343:"Перевёрнутый знак",122745:"Ночной знак",500663:"Стадо на лугу",
       418281:"Коровы у здания",572517:"Белый медведь и птица",80671:"На лыжах",
       577539:"Миска с десертом",486438:"Тарелка пончиков",238866:"Выпечка на решётке",
       502737:"Пончик с глазурью",180560:"Женщины с тортом",39956:"Комната",
       321214:"За столом",474028:"Футбол",397133:"Кухня",252219:"Улица",
       403385:"Душевая",6818:"Два ведра",458054:"Сантехника"}
assert set(NAMES)==set(PH)


def url(path):
    if path.parent.name=="canny":
        return "data:image/png;base64,"+base64.b64encode(path.read_bytes()).decode()
    b=io.BytesIO()
    im=Image.open(path).convert("RGB")
    im.save(b,"JPEG",quality=90,subsampling=0,optimize=True)
    return "data:image/jpeg;base64,"+base64.b64encode(b.getvalue()).decode()


def armname(tag):
    arm=ARMS[tag]
    if arm.method=="control":
        return "Без адаптера"
    label="IP-Adapter" if arm.method=="ip" else "LoRA r"+str(arm.rank)
    num=lambda v: f"{v:.1f}".replace(".",",")
    weights=arm.scales()
    return label+" · "+num(weights[0])+(" → "+num(weights[-1]) if arm.mode!="flat" else "")


def payload(live=False,partial=False):
    meta=check_data()
    scores={}
    base=HERE
    if live:
        base=ROOT/"tmp/live"
    if (base/"metrics.json").exists():
        scores={(r["tag"],r["image_id"],r["seed"]):r for r in read(base/"metrics.json")}
    vis={}
    if (base/"visual.csv").exists():
        vis={(r["tag"],int(r["image_id"]),17):(int(r["score"]),r["sha256"])
             for r in csv.DictReader((base/"visual.csv").open())}
    keys=list(dict.fromkeys([*MAIN,*ARMS]))
    ref=next(v for v in meta["style_images"] if v["row_idx"]==198)
    ids=list(dict.fromkeys([303818,500663,297343,*TEST,*DEV]))
    data={"live":live,"ref":url(ROOT/"data"/ref["path"]),"labels":{t:armname(t) for t in keys},"items":[]}
    if not live and not partial:
        assert len(scores)==205 and len(vis)==185
    total=0
    for i in ids:
        p=PH[i]
        item=dict(id=i,title=NAMES[i],split=p["split"],photo=url(ROOT/"data"/p["path"]),
                  canny=url(ROOT/"outputs/canny"/f"{i:012d}.png"),seeds={})
        for s in [17,29,43]:
            variants={}
            for tag in keys:
                key=(tag,i,s)
                if key not in scores:
                    continue
                m=scores[key]
                row=read(base/"runs"/tag/f"{i:012d}_{s}.json" if not live else base/tag/f"{i:012d}_{s}.json")
                path=ROOT/row["output"]
                assert sha(path)==m["output_sha256"]==row["output_sha256"]
                if key in vis:
                    assert vis[key][1]==m["output_sha256"]
                assert item.setdefault("prompt",row["prompt"])==row["prompt"]
                variants[tag]=dict(data=url(path),f1=m["edge_f1"],dino=m["dino_cosine"],time=m["seconds"],
                                   style=vis.get(key,[None])[0],filtered=m["filtered"],steps=row["steps"],
                                   noise=row["noise_sha256"][:12],weights=row["scales"])
            if len(variants)>1:
                item["seeds"][s]=variants
                total+=len(variants)
        if item["seeds"]:
            data["items"].append(item)
    if not live and not partial:
        assert total==205
    assert total>1
    return data


def build(live=False,partial=False):
    data=payload(live,partial)
    out=ROOT/("tmp/live/LIVE.html" if live else "tmp/preview.html" if partial else "output/DEMO.html")
    out.parent.mkdir(parents=True,exist_ok=True)
    content=(ROOT/"tools/gallery.html").read_text()
    assert content.count("/*EXPERIMENT*/")==1
    out.write_text(content.replace("/*EXPERIMENT*/",json.dumps(data,ensure_ascii=False,separators=(",",":")).replace("</","<\\/")))
    print(f"{out}  ·  {len(data['items'])} фото, {out.stat().st_size/1e6:.1f} МБ",flush=True)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--partial",action="store_true",help="Preview completed pairs during a run")
    args=p.parse_args()
    build(partial=args.partial)
