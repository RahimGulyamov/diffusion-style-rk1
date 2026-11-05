import hashlib
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parent
def read(path):
    return json.loads((ROOT/path).read_text())
def write(path, value):
    p = ROOT/path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def check_data():
    m = read('data/manifest.json')
    assert len(m['style_images']) == 50 and len(m['photos']) == 25
    for r in m['style_images'] + m['photos']:
        assert sha(ROOT/'data'/r['path']) == r['sha256'], r['path']
    return m
