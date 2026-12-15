"""Recreate the exact 75 inputs pinned by the stage 1 manifest, even without the HF rows API."""
import argparse
import hashlib
import io
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image, ImageOps
from common import ROOT, read, sha

REVISION="d559852d2b232e0fcf195e775866964f0564f2b5"
SHARD_URL=f"https://huggingface.co/datasets/huggan/wikiart/resolve/{REVISION}/data/train-00000-of-00072.parquet"
SHARD_HASH="04a2de8091c0e25704f736bb64073366ca0db1bc50a6104288188f19d694d069"
SHARD=ROOT/"tmp/wiki-first.parquet"


def download(url,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    tmp=target.with_suffix(target.suffix+".part")
    for n in range(4):
        try:
            req=urllib.request.Request(url,headers={"User-Agent":"StyleTransferCourse/2.0"})
            with urllib.request.urlopen(req,timeout=180) as f, tmp.open("wb") as dst:
                size=0
                while chunk:=f.read(2**20):
                    size+=len(chunk)
                    dst.write(chunk)
                if f.headers.get("Content-Length") and int(f.headers["Content-Length"])!=size:
                    raise IOError("Incomplete download")
            tmp.replace(target)
            return
        except Exception:
            if n==3:raise
            time.sleep(2**n)


def verify(path,expected):
    if sha(path)!=expected:
        raise ValueError(f"Unexpected hash for {path}. Check pinned library versions and original data.")


def prepare(data,row,raw,art=False):
    out=data/row["path"]
    out.parent.mkdir(parents=True,exist_ok=True)
    im=Image.open(io.BytesIO(raw)).convert("RGB")
    if art:
        # The HF datasets viewer used to prepare stage 1 decoded and re-encoded each JPEG.
        # Match that conversion before the fixed 512 crop. Reject unexpected hashes.
        intermediate=io.BytesIO()
        im.save(intermediate,format="JPEG",quality=75)
        im=Image.open(io.BytesIO(intermediate.getvalue())).convert("RGB")
    im=ImageOps.fit(im,(512,512),method=Image.Resampling.LANCZOS,centering=(.5,.5))
    part=out.with_suffix(".png.part")
    im.save(part,format="PNG")
    verify(part,row["sha256"])
    os.replace(part,out)


def restore_wiki(data,missing):
    import pyarrow.parquet as pq
    if not SHARD.is_file():
        print("Downloading WikiArt shard 0 (522 MB)",flush=True)
        download(SHARD_URL,SHARD)
    digest=hashlib.sha256()
    with SHARD.open("rb") as f:
        for block in iter(lambda:f.read(2**20),b""):
            digest.update(block)
    if digest.hexdigest()!=SHARD_HASH:
        raise ValueError("Cannot verify tmp/wiki-first.parquet. Move the file aside and try again.")
    indices={r["row_idx"]:r for r in missing}
    base=0
    for batch in pq.ParquetFile(SHARD).iter_batches(columns=["image"],batch_size=32,use_threads=False):
        for j in range(len(batch)):
            row=indices.get(base+j)
            if row is None:
                continue
            prepare(data,row,batch.column(0)[j].as_py()["bytes"],art=True)
            print("WikiArt",base+j,"OK",flush=True)
        base+=len(batch)
        if base>max(indices):
            break


def main(data):
    manifest=read("data/manifest.json")
    def missing(key):
        result=[]
        for row in manifest[key]:
            path=data/row["path"]
            if path.is_file(): verify(path,row["sha256"])
            else: result.append(row)
        return result
    art,photos=missing("style_images"),missing("photos")
    if art: restore_wiki(data,art)
    def get_photo(row):
        path=ROOT/"tmp/coco_download"/f'{row["image_id"]:012d}.jpg'
        download(row["source"],path)
        prepare(data,row,path.read_bytes())
        print("COCO",row["image_id"],"OK",flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(get_photo,photos))
    if missing("style_images") or missing("photos"):
        raise FileNotFoundError("The input set is incomplete")
    print("PASS. All 50 WikiArt and 25 COCO PNG files verified against the stage 1 manifest.")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--destination",type=Path,default=ROOT/"data")
    main(p.parse_args().destination)
