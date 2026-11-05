import json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1]
records=json.loads((ROOT/'outputs/records.json').read_text())
font_path='/Users/r.gulyamov/.cache/codex-runtimes/codex-primary-runtime/dependencies/native/poppler/poppler/fonts/DejaVuSans.ttf'
font=ImageFont.truetype(font_path,14) if Path(font_path).exists() else ImageFont.load_default()
size=200
gallery=Image.new('RGB',(5*size,5*(size+26)), '#EDF1F5')
draw=ImageDraw.Draw(gallery)
for i,r in enumerate(records):
    x,y=(i%5)*size,(i//5)*(size+26)
    gallery.paste(Image.open(ROOT/r['output']).convert('RGB').resize((size,size)),(x,y))
    label=f"{r['image_id']} | {r['split']}"+(' | filtered' if r['nsfw_detected'] else '')
    draw.text((x+5,y+size+4),label,fill='#17233A',font=font)
gallery.save(ROOT/'outputs/gallery.jpg',quality=92)
print('Gallery:',len(records),'outputs')
