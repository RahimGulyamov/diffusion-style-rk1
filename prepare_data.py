"""Deterministic small WikiArt/COCO subset. No complete dataset downloads."""
import hashlib
import io
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
API = 'https://datasets-server.huggingface.co/rows'

def fetch(url):
    for attempt in range(5):
        try:
            request = urllib.request.Request(url, headers={'User-Agent': 'StyleTransferRK1/1.0'})
            with urllib.request.urlopen(request, timeout=120) as r:
                return r.read()
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)

def rows(dataset, offset, length):
    q = urllib.parse.urlencode(dict(dataset=dataset, config='default', split='train' if 'wikiart' in dataset else 'validation', offset=offset, length=length))
    raw = fetch(API + '?' + q)
    obj = json.loads(raw)
    if 'rows' not in obj:
        raise RuntimeError(obj)
    return obj

def save_image(url, relative):
    target = DATA / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        image = Image.open(io.BytesIO(fetch(url))).convert('RGB')
        # One fixed transform, shared by training and evaluation inputs.
        image = ImageOps.fit(image, (512, 512), method=Image.Resampling.LANCZOS, centering=(.5, .5))
        image.save(target, format='PNG')
    return hashlib.sha256(target.read_bytes()).hexdigest()

def main():
    DATA.mkdir(exist_ok=True)
    existing = json.loads((DATA/'manifest.json').read_text()) if (DATA/'manifest.json').exists() else None
    manifest = {'style': 'Impressionism', 'preprocessing': 'RGB; center square crop; Lanczos resize 512x512',
        'wikiart_license': 'unknown (HF card); artwork rights are separate; research subset, no blanket CC claim',
        'coco_license': 'per-image Flickr license id; annotations CC BY 4.0', 'style_images': [], 'photos': []}
    candidates = []
    allowed_artists = {'claude-monet', 'pierre-auguste-renoir', 'camille-pissarro', 'alfred-sisley',
                       'edgar-degas', 'childe-hassam', 'john-singer-sargent', 'eugene-boudin', 'paul-cezanne'}
    manifest['selection'] = {'wikiart_style': 'Impressionism', 'allowed_artists': sorted(allowed_artists),
                             'coco_license_id': 4, 'order': 'ascending dataset row index'}
    for offset in range(0, 3000, 100):
        batch = rows('huggan/wikiart', offset, 100)
        artists = next(f for f in batch['features'] if f['name'] == 'artist')['type']['names']
        styles = next(f for f in batch['features'] if f['name'] == 'style')['type']['names']
        selected = [r for r in batch['rows'] if styles[r['row']['style']] == 'Impressionism'
                    and artists[r['row']['artist']] in allowed_artists]
        candidates.extend(selected)
        if len(candidates) >= 50:
            break
    if len(candidates) < 50:
        raise RuntimeError('Not enough Impressionism rows; do not silently change style')
    for i, r in enumerate(candidates[:50]):
        row, idx = r['row'], r['row_idx']
        split = 'train' if i < 40 else 'dev' if i < 45 else 'reference'
        relative = f'style/{split}/{idx:06d}.png'
        sha = save_image(row['image']['src'], relative)
        manifest['style_images'].append(dict(row_idx=idx, artist=artists[row['artist']], style='Impressionism', split=split, path=relative, sha256=sha,
            source='https://huggingface.co/datasets/huggan/wikiart', asset_path=row['image']['src'].split('?')[0]))
        print('style', i+1, idx, split, flush=True)
    coco_rows = []
    for offset in range(0, 1000, 100):
        coco_rows.extend(r for r in rows('phiyodr/coco2017', offset, 100)['rows'] if r['row']['license'] == 4)
        if len(coco_rows) >= 25: break
    if len(coco_rows) < 25: raise RuntimeError('Need 25 COCO Attribution images')
    for i, r in enumerate(coco_rows[:25]):
        row = r['row']
        # Official COCO S3 bucket, using path addressing for a valid TLS hostname.
        url = row['coco_url'].replace('http://images.cocodataset.org/', 'https://s3.amazonaws.com/images.cocodataset.org/')
        relative = f"coco/{row['image_id']:012d}.png"
        sha = save_image(url, relative)
        manifest['photos'].append(dict(image_id=row['image_id'], row_idx=r['row_idx'], split='dev' if i < 5 else 'test', path=relative,
            caption=row['captions'][0], source=url, flickr_url=row['flickr_url'], license_id=row['license'], sha256=sha))
        print('coco', i+1, row['image_id'], flush=True)
    all_hashes = [r['sha256'] for r in manifest['style_images'] + manifest['photos']]
    if len(set(all_hashes)) != 75:
        raise RuntimeError('Exact duplicates detected')
    if existing is not None and existing != manifest:
        raise RuntimeError('Metadata or selection differs from saved manifest; preserve original split and investigate dataset drift')
    (DATA/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    print('Saved manifest: 40 train + 5 style dev + 5 reference; 5 photo dev + 20 test')

if __name__ == '__main__':
    main()
