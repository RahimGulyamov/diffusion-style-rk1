"""Additional descriptive checks for the parameter slide and memory note. Standard library only."""
from statistics import mean, median
from common import ROOT, read, write
from final_protocol import MAIN, DEV, TEST, ARMS

OUT = ROOT / "final"
IP = ["ip_03", "ip_06", "ip_09"]
LORA = [t for t, a in ARMS.items() if a.method == "lora" and a.mode == "flat"]


def compute():
    rows = {(m["tag"], m["image_id"]): m for m in read(OUT / "metrics.json") if m["seed"] == 17}

    def shared(tags):
        ids = [i for i in DEV if not any(rows[t, i]["filtered"] for t in tags)]
        if not ids:
            return {"ids": [], "scores": {}}
        scores = {}
        for t in tags:
            scores[t] = {key: mean(rows[t, i][key] for i in ids)
                         for key in ("edge_f1", "dino_cosine")}
        return {"ids": ids, "scores": scores}

    def memory(tag):
        observations = []
        for i in TEST:
            data = read(OUT / "runs" / tag / f"{i:012d}_17.json")
            assert rows[tag, i]["output_sha256"] == data["output_sha256"]
            if data["mps_driver_at_end_gib"] is None:
                return None
            observations.append(data["mps_driver_at_end_gib"])
        return median(observations)

    return {
        "description": "Seed 17. Common non-filtered dev photos within each method, fixed weights only. "
                       "Memory is the median MPS driver reading at the end of a call on 20 test photos, not peak.",
        "dev_ip": shared(IP),
        "dev_lora": shared(LORA),
        "test_mps_driver_at_end_gib": {t: memory(t) for t in MAIN}
    }


if __name__ == "__main__":
    result = compute()
    write(OUT / "supplement.json", result)
    print(result["dev_ip"])
    print(result["test_mps_driver_at_end_gib"])
