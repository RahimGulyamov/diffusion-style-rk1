"""Optional offline scoring sheet and agreement check. Never updates the published scores."""
import argparse
import base64
import hashlib
import json
from itertools import combinations
from pathlib import Path
from statistics import mean
from common import ROOT, read, sha
from review_order import block, order

ARCHIVE = ROOT / "final"
SPLITS = ("test", "dev")


def panel_index():
    images = []
    for name in SPLITS:
        for i in block(name)[0]:
            ids = order(name, i)
            files = [ARCHIVE / "runs" / tag / f"{i:012d}_17.png" for tag in ids]
            digest = hashlib.sha256("".join(sha(p) for p in files).encode()).hexdigest()
            images.append(dict(split=name, photo=str(i), count=len(ids), digest=digest))
    return images


def fingerprint(items):
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()


def build():
    from review_style import panel, PANEL
    from common import check_data
    check_data()
    index = panel_index()
    key = fingerprint(index)
    for item in index:
        name, i = item["split"], int(item["photo"])
        panel(name, i)
        binary = (PANEL / f"{name}_{i}.jpg").read_bytes()
        item["src"] = "data:image/jpeg;base64," + base64.b64encode(binary).decode("ascii")
    template = (ROOT / "tools/review.html").read_text(encoding="utf-8")
    content = template.replace("/*PANELS*/", json.dumps(index)).replace("/*VERSION*/", json.dumps(key))
    out = ROOT / "output/REVIEW.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(content, encoding="utf-8")
    print(out, len(index), "panels")


def read_answers(path, key):
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("archive") != key:
        raise ValueError(f"{path} belongs to another set of images or another panel order")
    scores = {}
    for name in SPLITS:
        for i in block(name)[0]:
            tags = order(name, i)
            values = data["ratings"][name][str(i)]
            if len(values) != len(tags):
                raise ValueError(f"Wrong number of scores for photo {i}")
            for tag, value in zip(tags, values):
                if type(value) is not int or not 1 <= value <= 5:
                    raise ValueError(f"Missing score for {i}")
                if read(ARCHIVE / "runs" / tag / f"{i:012d}_17.json")["nsfw_detected"] and value != 1:
                    raise ValueError(f"Filtered output for {i} must be scored 1")
                scores[name, i, tag] = value
    return scores


def compare(paths):
    if len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("Please supply each respondent file once")
    key = fingerprint(panel_index())
    groups = [read_answers(p, key) for p in paths]
    for name in SPLITS:
        ids, tags = block(name)
        print(name, "respondents", len(groups), "photos", len(ids))
        for tag in tags:
            means = [mean(r[name, i, tag] for i in ids) for r in groups]
            print(tag, "pooled", round(mean(means), 3), "individual", [round(v, 3) for v in means])
        for a, b in combinations(range(len(groups)), 2):
            diffs = [abs(groups[a][name, i, tag] - groups[b][name, i, tag]) for i in ids for tag in tags]
            print("respondents", a + 1, b + 1, "exact fraction", round(diffs.count(0) / len(diffs), 3),
                  "mean absolute difference", round(mean(diffs), 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("answers", type=Path, nargs="*")
    args = parser.parse_args()
    if args.answers:
        compare(args.answers)
    else:
        build()
