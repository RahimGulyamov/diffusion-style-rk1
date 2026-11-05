"""Integrity checks without downloading models or importing PyTorch."""
import argparse
import hashlib
import json
import math
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def load(path): return json.loads((ROOT/path).read_text())
def sha(path): return hashlib.sha256((ROOT/path).read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data-only',action='store_true');args=ap.parse_args()
    m,cfg=load('data/manifest.json'),load('config.json')
    styles,photos=m['style_images'],m['photos']
    assert len(styles)==50 and len(photos)==25
    assert {s:sum(r['split']==s for r in styles) for s in ['train','dev','reference']}=={'train':40,'dev':5,'reference':5}
    assert sum(r['split']=='test' for r in photos)==20
    for r in styles+photos:
        assert sha('data/'+r['path'])==r['sha256'],r['path']
        header=(ROOT/'data'/r['path']).read_bytes()[:24]
        assert header[:8]==b'\x89PNG\r\n\x1a\n' and int.from_bytes(header[16:20],'big')==512 and int.from_bytes(header[20:24],'big')==512
    assert len(set(r['sha256'] for r in styles+photos))==75
    if args.data_only:
        print('PASS: 75 images; fixed splits; dimensions; hashes; no exact duplicates');return
    records,metrics=load('outputs/records.json'),load('outputs/metrics.json')
    assert len(records)==len(metrics)==25*len(cfg['seeds'])
    expected={(p['image_id'],s) for p in photos for s in cfg['seeds']}
    assert {(r['image_id'],r['seed']) for r in records}==expected
    assert {(r['image_id'],r['seed']) for r in metrics}==expected
    fp=hashlib.sha256(json.dumps(load('outputs/config_used.json'),sort_keys=True).encode()).hexdigest()
    for r in records:
        assert r['fingerprint']==fp and sha(r['output'])==r['output_sha256']
        assert sha(f"outputs/noise/{r['seed']}.npy")==r['noise_sha256']
        assert r['nsfw_detected'] is None or isinstance(r['nsfw_detected'],bool)
        # Blocked black outputs remain in the denominator and in the report.
    for r in metrics:
        assert math.isfinite(r['dino_cosine']) and -1.00001<=r['dino_cosine']<=1.00001
        assert 0<=r['edge_f1']<=1 and r['seconds']>0
    summary=load('outputs/summary.json')
    for split in ['dev','test']:
        subset=[r for r in metrics if r['split']==split]
        assert summary[split]['n_outputs']==len(subset)
        for key in ['edge_f1','dino_cosine','seconds']:
            assert abs(summary[split][key]['mean']-sum(r[key] for r in subset)/len(subset))<1e-7
    print('PASS: complete baseline; hashes; noise; config; metric bounds; aggregate means')
    print('Safety-filtered outputs (included):',sum(bool(r['nsfw_detected']) for r in records))
if __name__=='__main__':main()
