"""外部模型与基线的逐题答案计分（论文表 3、表 7、附录 D）。

读 data/external_models/*.jsonl（每行 id、answer，以及可选的 ok、finish_reason、output_tokens 等），
答案取自 data/test_cache.npz 中的 gold。写满预算未作答或接口失败的题按错计。
用法：
  python scripts/score_external.py                          # 全部文件
  python scripts/score_external.py --strict-tokens 64000    # 64k 严格口径：累计输出超过上限的题记为未作答
"""
import argparse, glob, json, os
import numpy as np

SUBSETS = ['VR_numerical', 'VR_attribute', 'VL_quantitative', 'VL_attribute']


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dir', default='data/external_models')
    ap.add_argument('--cache', default='data/test_cache.npz'); ap.add_argument('--strict-tokens', type=int, default=0); a = ap.parse_args()
    z = np.load(a.cache, allow_pickle=False); ids = z['ids'].tolist()
    gold = dict(zip(ids, z['gold'].tolist())); sub = dict(zip(ids, z['subset'].tolist()))
    print(f"{'model':40s}" + ''.join(f'{s:>18s}' for s in SUBSETS) + f"{'overall':>14s}")
    for f in sorted(glob.glob(os.path.join(a.dir, '*.jsonl'))):
        R = {r['id']: r for r in map(json.loads, open(f))}
        def ok(r):
            if r is None or r.get('ok') is False or r.get('answer') not in ('A', 'B', 'C', 'D'): return False
            if a.strict_tokens and (r.get('output_tokens') or 0) > a.strict_tokens: return False
            return 'ABCD'.index(r['answer']) == gold[r['id']]
        hit = {i: ok(R.get(i)) for i in ids}
        cells = []
        for s in SUBSETS:
            ix = [i for i in ids if sub[i] == s]; c = sum(hit[i] for i in ix); cells.append(f'{100 * c / len(ix):5.1f} ({c:3d})'.rjust(18))
        c = sum(hit.values())
        print(f'{os.path.basename(f)[:-6]:40s}' + ''.join(cells) + f'{100 * c / len(ids):5.1f} ({c:3d})'.rjust(14))


if __name__ == '__main__':
    main()
