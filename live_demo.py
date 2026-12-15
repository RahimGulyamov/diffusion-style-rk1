"""Run an actual fresh pair, evaluate both images, and show them without touching the study."""
import argparse
import gc
import json
from pathlib import Path
import webbrowser
from common import ROOT, read
from final_protocol import TEST, DEV


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--photo",type=int,default=303818,choices=TEST+DEV)
    p.add_argument("--steps",type=int,default=30)
    p.add_argument("--no-open",action="store_true",help="Build HTML without launching browser")
    args=p.parse_args()
    if not 2<=args.steps<=50:
        p.error("Choose between 2 and 50 steps")
    print("1/3  Загружаю модели, затем генерирую пару с одинаковыми текстом, контурами и шумом.",flush=True)
    from generate_style import run, sample_path
    from final_core import device, atomic_json
    from evaluate_style import Score
    from make_gallery import build
    out=ROOT/"tmp/live"
    jobs=[(tag,args.photo,17) for tag in ("ip_06","r8_08")]
    run(jobs,out,device(),steps=args.steps,replace=True)
    gc.collect()
    print("2/3  Считаю Canny F1 и DINO на двух новых результатах.",flush=True)
    scoring=Score()
    archive={(r["tag"],r["image_id"],r["seed"]):r for r in read("final/metrics.json")} if (ROOT/"final/metrics.json").exists() else {}
    rows=[]
    for job in jobs:
        rec=read(sample_path(out,*job))
        m=scoring.measure(rec)
        rows.append(m)
        print(f"{job[0]}    Edge F1 = {m['edge_f1']:.4f}    DINO = {m['dino_cosine']:.4f}    {m['seconds']:.1f} с",flush=True)
        if args.steps==30 and job in archive:
            print("PNG и архив совпадают по SHA-256" if archive[job]["output_sha256"]==m["output_sha256"]
                  else "PNG отличается от архивного. Сравните условия и оборудование.",flush=True)
    atomic_json(out/"metrics.json",rows)
    print("3/3  Сохраняю сравнение.",flush=True)
    path=build(live=True)
    if not args.no_open:
        webbrowser.open(path.as_uri())


if __name__=="__main__":
    main()
