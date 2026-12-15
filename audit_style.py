"""Offline audit for the final experiments (standard library only, no model download)."""
import argparse
import csv
import json
import math
from collections import Counter,defaultdict
from statistics import mean,median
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
    assert summary["total"]==len(rows)
    assert summary["filtered"]==sum(m["filtered"] for m in rows)
    assert math.isclose(summary["total_seconds"],sum(m["seconds"] for m in rows))
    assert summary["stage1_exact_png_matches"]==sum(
        scores["ip_06",i,17]["output_sha256"]==old[i]["output_sha256"] for i in TEST+DEV)
    for label,contrast in summary["differences"].items():
        a,b=label.split("-minus-")
        for key,groups in contrast.items():
            for mode,stats in groups.items():
                ids=[i for i in TEST if mode=="all" or not any(scores[t,i,17]["filtered"] for t in (a,b))]
                delta=[scores[a,i,17][key]-scores[b,i,17][key] for i in ids]
                assert len(delta)==stats["n"] and sum(d>0 for d in delta)==stats["wins"]
                assert abs(mean(delta)-stats["mean"])<1e-9
                assert min(delta)-1e-9<=stats["ci95"][0]<=stats["ci95"][1]<=max(delta)+1e-9
    for name,ids,tags in [("dev",DEV,ARMS),("test",TEST,MAIN)]:
        for tag in tags:
            items=[scores[tag,i,17] for i in ids]
            g=summary[name][tag]
            assert g["n"]==len(ids) and g["filtered"]==sum(m["filtered"] for m in items)
            assert math.isclose(g["median_seconds"],median(m["seconds"] for m in items))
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
    dev_art={p["row_idx"] for p in read("data/manifest.json")["style_images"] if p["split"]=="dev"}
    assert {(m["rank"],m["row_idx"],m["t"]) for m in probe["results"]}=={
        (r,i,t) for r in (0,4,8,16) for i in dev_art for t in (100,400,700,900)}
    assert all(r["row_idx"] not in TRAIN and math.isfinite(r["loss"]) for r in probe["results"])
    from visual_summary import compute
    import review_order
    responses=read(OUT/"visual_anonymous.json")
    for r in visual:
        name,i=r["split"],int(r["image_id"])
        pos=ord(r["position"])-ord("A")
        assert responses[name][str(i)][pos]==int(r["score"])
        assert review_order.order(name,i)[pos]==r["tag"]
    assert json.loads(json.dumps(compute()))==read(OUT/"visual_summary.json")
    from supplement import compute as compute_supplement
    assert compute_supplement()==read(OUT/"supplement.json")
    for filename in ["metrics.csv","adapter_effect.csv","palette.csv"]:
        with (OUT/filename).open() as f:
            lines=list(csv.DictReader(f))
        assert len(lines)>0
        if filename=="metrics.csv":
            assert len(lines)==205
            for r in lines:
                m=scores[r["tag"],int(r["image_id"]),int(r["seed"])]
                assert all(str(v)==r[k] for k,v in m.items())
        elif filename=="palette.csv":
            assert len(lines)==3*len([i for i in TEST if not any(scores[t,i,17]["filtered"] for t in MAIN[:3])])
            stats=read(OUT/"palette.json")["stats"]
            for tag,v in stats.items():
                items=[r for r in lines if r["tag"]==tag]
                assert len(items)==v["n"]
                assert all(abs(mean(float(r[k]) for r in items)-v[k])<1e-10 for k in ("reference","other_four"))
        else:
            data=read(OUT/"adapter_effect.json")
            for r in lines:
                i=int(r["image_id"])
                assert r["output_sha256"]==scores[r["tag"],i,17]["output_sha256"]
                assert r["control_sha256"]==scores["control",i,17]["output_sha256"]
                assert 0<=float(r["rgb_mae_255"])<=255
            for tag,v in data["test_joint"].items():
                items=[float(r["rgb_mae_255"]) for r in lines if r["tag"]==tag and int(r["image_id"]) in data["common_ids"]]
                assert len(items)==v["n"] and abs(mean(items)-v["mean"])<1e-10
    print("PASS: all 205 outputs, paired inputs/noise/Canny, layer schedules, 185 visual scores, 80 diagnostic errors and aggregate means")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--training",action="store_true")
    if p.parse_args().training:
        train_audit()
    else:
        audit()
