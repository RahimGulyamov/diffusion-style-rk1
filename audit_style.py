"""Offline audit for the final experiments (standard library only, no model download)."""
import argparse
import csv
import json
import math
from collections import Counter,defaultdict
from statistics import mean
from pathlib import Path
from common import ROOT, read, sha
from final_protocol import ARMS, MAIN, DEV, TEST, PHOTOS, matrix

OUT=ROOT/"final"
TRAIN={r["row_idx"] for r in read("data/manifest.json")["style_images"] if r["split"]=="train"}


def train_audit():
    orders=[]
    for rank in (4,8,16):
        run=OUT/"training"/f"r{rank}"
        summary=read(run/"summary.json")
        assert summary["frozen_before"]==summary["frozen_after"]
        assert summary["adapter_before"]!=summary["adapter_after"]
        assert summary["trainable"]==199296*rank
        assert summary["unique_paintings"]==40
        assert summary["steps" if "steps" in summary else "updates"]==240
        assert summary["checkpointing"] and summary["batch_size"]==1
        assert summary["lora_sha256"]==sha(run/"style.safetensors")
        steps=[json.loads(s) for s in (run/"steps.jsonl").read_text().splitlines()]
        assert [s["step"] for s in steps]==list(range(1,241))
        assert Counter(s["row_idx"] for s in steps)==Counter({i:6 for i in TRAIN})
        assert all(math.isfinite(s["loss"]) and math.isfinite(s["grad_norm"]) and s["grad_norm"]>0 for s in steps)
        orders.append([(s["row_idx"],s["t"]) for s in steps])
    assert orders[0]==orders[1]==orders[2]
    print("PASS: three ranks, 40 training images x 6, 720 updates, paired order/t, frozen UNet and LoRA hashes")


def audit():
    train_audit()
    rows=read(OUT/"metrics.json")
    scores={(r["tag"],r["image_id"],r["seed"]):r for r in rows}
    design=read(OUT/"design.json")
    expected={tuple(j) for b in design["blocks"].values() for j in b}
    assert expected=={j for b in ("dev","test","seeds") for j in matrix(b)}
    assert set(scores)==expected and len(rows)==len(expected)==205
    old={r["image_id"]:r for r in read("outputs/records.json")}
    photos={r["image_id"]:r for r in PHOTOS}
    ref=next(r for r in read("data/manifest.json")["style_images"] if r["row_idx"]==198)
    assert ref["split"]=="reference" and ref["row_idx"] not in TRAIN
    assert len(set(DEV)&set(TEST))==0
    conditions=defaultdict(set)
    for (tag,i,s),m in scores.items():
        arm=ARMS[tag]
        p=OUT/"runs"/tag/f"{i:012d}_{s}.json"
        r=read(p)
        assert r["arm"]==arm.spec()==design["arms"][tag]
        assert r["image_id"]==i and r["seed"]==s and r["split"]==photos[i]["split"]==m["split"]
        assert r["prompt"]==old[i]["prompt"]==photos[i]["caption"]+read("config.json")["style_prompt"]
        assert r["source_sha256"]==photos[i]["sha256"]
        assert r["canny_sha256"]==sha(ROOT/"outputs/canny"/f"{i:012d}.png")
        assert r["noise_sha256"]==sha((ROOT/"outputs" if s==17 else OUT)/"noise"/f"{s}.npy")
        assert r["config_sha256"]==sha(ROOT/"config.json")
        assert r["revisions_sha256"]==sha(ROOT/"outputs/model_revisions.json")
        assert r["manifest_sha256"]==sha(ROOT/"data/manifest.json")
        assert r["steps"]==30 and len(r["scales"])==len(r["timesteps"])==30
        assert r["timesteps"]==[1+33*k for k in range(29,-1,-1)]
        assert all(abs(v-w)<1e-6 for v,w in zip(arm.scales(),r["scales"]))
        assert math.isclose(mean(r["scales"]),arm.mean,abs_tol=1e-6)
        assert r["reference_sha256"]==(ref["sha256"] if arm.method=="ip" else None)
        assert r["adapter_sha256"]==(read(OUT/f"training/r{arm.rank}/summary.json")["lora_sha256"] if arm.rank else None)
        assert r["output"]==str(p.with_suffix(".png").relative_to(ROOT))
        assert r["output_sha256"]==m["output_sha256"]==sha(ROOT/r["output"])
        assert m["filtered"]==r["nsfw_detected"] and 0<=m["edge_f1"]<=1 and -1<=m["dino_cosine"]<=1
        assert m["seconds"]==r["seconds"] and m["seconds"]>0
        if m["filtered"]:
            assert m["edge_f1"]==0.
        conditions[i,s].add((r["source_sha256"],r["prompt"],r["noise_sha256"],r["canny_sha256"],
                             r["device"],r["config_sha256"],tuple(r["timesteps"])))
    assert all(len(x)==1 for x in conditions.values())
    summary=read(OUT/"summary.json")
    for name,ids,tags in [("dev",DEV,ARMS),("test",TEST,MAIN)]:
        for tag in tags:
            items=[scores[tag,i,17] for i in ids]
            g=summary[name][tag]
            assert g["n"]==len(ids) and g["filtered"]==sum(m["filtered"] for m in items)
            for key in ("edge_f1","dino_cosine","seconds"):
                assert abs(mean(m[key] for m in items)-g[key])<1e-8
    visual=list(csv.DictReader((OUT/"visual.csv").open()))
    assert len(visual)==185
    assert {(r["tag"],int(r["image_id"]),int(r["seed"])) for r in visual}=={j for j in expected if j[2]==17}
    for r in visual:
        score=scores[r["tag"],int(r["image_id"]),17]
        assert r["sha256"]==score["output_sha256"] and 1<=int(r["score"])<=5
        if score["filtered"]:
            assert int(r["score"])==1
    probe=read(OUT/"validation_probe.json")
    assert len(probe["results"])==80
    assert all(r["row_idx"] not in TRAIN and math.isfinite(r["loss"]) for r in probe["results"])
    print("PASS: all 205 outputs, paired inputs/noise/Canny, layer schedules, 185 visual scores, 80 diagnostic errors and aggregate means")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--training",action="store_true")
    if p.parse_args().training:
        train_audit()
    else:
        audit()
