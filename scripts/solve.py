"""第 4 步（CPU）：逐格读数 → 规则归纳 → 答案与依据。
用法：python scripts/solve.py --work work      # 没有 wide.npz 时不用广镜"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rulelens import readings as R
from rulelens.solver import RuleLens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', required=True)
    a = ap.parse_args()
    work = Path(a.work)
    cand, ans = {}, {}
    for c in json.load(open(work / 'candidates.json')):
        cand.setdefault(c['item'], []).append(c)
    for r in map(json.loads, open(work / 'close_up.jsonl')):
        ans.setdefault(r['item'], []).append(r)
    wide = {}
    if (work / 'wide.npz').exists():
        z = np.load(work / 'wide.npz')
        wide = dict(zip(map(str, z['ids']), z['x']))
    lens = RuleLens()
    with open(work / 'answers.jsonl', 'w') as f:
        for j in json.load(open(work / 'jobs.json')):
            if not j['layout']['complete']:
                r = dict(id=j['id'], answer=None)          # 论文中这类题由 4B 直接作答
            else:
                best, prob = R.collect(cand.get(j['id'], []), ans.get(j['id'], []))
                cells = R.measure(j['image'], j['layout'], j['panels'], best, prob)
                r = dict(id=j['id'], **lens.solve(j['layout'], cells, wide.get(j['id'])))
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
            print(r['id'], r['answer'], (r.get('trace') or [None])[0], flush=True)


if __name__ == '__main__':
    main()
