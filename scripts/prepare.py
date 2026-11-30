"""第 1 步（CPU）：整题图像 → 版面、逐格小图、局部候选。
用法：python scripts/prepare.py --items items.jsonl --out work      # items 每行 {"id", "image", "question"}"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rulelens import readings as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--items', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out)
    (out / 'panels').mkdir(parents=True, exist_ok=True)
    (out / 'crops').mkdir(exist_ok=True)
    jobs, cands = [], []
    for r in map(json.loads, open(a.items)):
        lay = R.parse_layout(r['image'], r.get('question', ''))
        job = dict(id=r['id'], image=str(r['image']), layout=lay, panels={})
        if lay['complete']:
            im = R.scaled(r['image'])
            for pos, box in R.panels(lay):
                p = out / 'panels' / f"{r['id']}_{pos}.png"
                R.crop_panel(im, box).save(p)
                job['panels'][pos] = str(p)
                for c in R.local_candidates(p, pos):
                    f = out / 'crops' / f"{r['id']}_{c['id'].replace('|', '_')}.png"
                    c['image'].save(f)
                    cands.append(dict(item=r['id'], id=c['id'], q=c['q'], image=str(f)))
        jobs.append(job)
        print(r['id'], lay['kind'], 'ok' if lay['complete'] else 'layout not parsed', flush=True)
    json.dump(jobs, open(out / 'jobs.json', 'w'), ensure_ascii=False)
    json.dump(cands, open(out / 'candidates.json', 'w'), ensure_ascii=False)
    print('items', len(jobs), 'candidates', len(cands))


if __name__ == '__main__':
    main()
