"""Report all ordinal responses, paired differences, and the planned decision thresholds."""
from collections import Counter
import csv
from statistics import mean,median
from common import ROOT,read,write
from final_protocol import TEST,DEV,MAIN,ARMS

OUT=ROOT/"final"


def score_files():
    metrics={(r["tag"],r["image_id"]):r for r in read(OUT/"metrics.json") if r["seed"]==17}
    ratings={}
    with (OUT/"visual.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            k=r["tag"],int(r["image_id"])
            assert k not in ratings and int(r["seed"])==17
            assert metrics[k]["output_sha256"]==r["sha256"]
            ratings[k]=int(r["score"])
    assert set(ratings)==set(metrics) and len(ratings)==185
    return metrics,ratings


def subset(rows,ids,methods):
    """Require non-filtered output from every named method on the same photographs."""
    return [i for i in ids if all(not rows[t,i]["filtered"] for t in methods)]


def group(ratings,tag,ids):
    v=[ratings[tag,i] for i in ids]
    dist=Counter(v)
    return dict(n=len(v),mean=mean(v),median=median(v),distribution={k:dist[k] for k in (1,2,3,4,5)})


def compare(rows,ratings,a,b,ids):
    v=[ratings[a,i]-ratings[b,i] for i in ids]
    metrics={k:mean(rows[a,i][k]-rows[b,i][k] for i in ids) for k in ("edge_f1","dino_cosine")}
    return dict(n=len(ids),difference=mean(v),wins=sum(x>0 for x in v),ties=v.count(0),
                losses=sum(x<0 for x in v),**metrics)


def compute():
    rows,ratings=score_files()
    result={"assessor":"single multimodal AI assistant, labels shuffled; descriptive only",
            "primary_rule":"style difference >= 0.5, both other mean differences >= -0.03 vs fixed IP-Adapter 0.6"}
    test_pairs=[("r8_08","ip_06"),("r8_08","control"),("ip_06","control"),
                ("r8_up","r8_08"),("ip_up","ip_06"),("r8_up","ip_up")]
    for name,ids,tags in [("test",TEST,MAIN),("dev",DEV,ARMS)]:
        full={t:group(ratings,t,ids) for t in tags}
        common=subset(rows,ids,tags)
        pairs=test_pairs if name=="test" else [(t,"ip_06") for t in tags if t!="ip_06"]
        result[name]=dict(all=full,common_ids=common,common={t:group(ratings,t,common) for t in tags},
            contrasts={a+"-minus-"+b:{"all":compare(rows,ratings,a,b,ids),
                         "joint_valid":compare(rows,ratings,a,b,subset(rows,ids,[a,b]))} for a,b in pairs})
    d=result["test"]["contrasts"]["r8_08-minus-ip_06"]["all"]
    result["passes_numerical_rule"]=d["difference"]>=.5 and min(d["edge_f1"],d["dino_cosine"])>=-.03
    return result


if __name__=="__main__":
    result=compute()
    write(OUT/"visual_summary.json",result)
    print(result["test"]["contrasts"]["r8_08-minus-ip_06"])
    print("Descriptive success criterion met:",result["passes_numerical_rule"])
