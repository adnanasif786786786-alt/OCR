"""Stacked transcription sheet per page: each line crop with its id, for hand transcription.
    python scripts/make_sheets.py datasets/namaz 31 32 33 34   (pages; empty = all)
"""
import json, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
base=Path(sys.argv[1]); out=Path('/tmp/sheets'); out.mkdir(exist_ok=True)
recs=[json.loads(l) for l in open(base/'lines.jsonl')]
pages=[int(x) for x in sys.argv[2:]] or sorted(set(r['page'] for r in recs))
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',20)
tag=base.name
for p in pages:
    rs=sorted([r for r in recs if r['page']==p], key=lambda r:r['line_order'])
    ims=[(r['id'].split('_')[-1], Image.eval(Image.open(base/r['crop']), lambda v:255-v)) for r in rs]
    if not ims: continue
    W=max(i.width for _,i in ims)+70; H=sum(i.height+6 for _,i in ims)+10
    sh=Image.new('L',(W,H),255); d=ImageDraw.Draw(sh); y=5
    for lid,i in ims:
        sh.paste(i,(70,y)); d.text((2,y+i.height//2-10),lid[1:],font=font,fill=0)
        d.line([(0,y+i.height+3),(W,y+i.height+3)],fill=200); y+=i.height+6
    sh.save(out/f'{tag}_p{p:02d}.png')
print('sheets:', [f'{tag}_p{p:02d}' for p in pages])
