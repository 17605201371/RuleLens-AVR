"""测试集复现（论文表 3 的 RuleLens 与无模型两行、表 5 与附录表 I2 的五组拆解）。

只读 data/test_cache.npz（781 道测试题的求解输入）和 data/models/ 下的定型权重与门控，不需要原图、读数或 GPU。
  - 版面可解析的 731 题：五组得分 = Σ_a w_a·g_a(x)·U_{o,a}（各组分别去掉门控或权重），取最大者；
  - 版面无法解析的 50 题：五组都用同一个 4B 零样本回退答案（论文 4.7 节）。
先出全部预测，再读答案计分；区间为对题目的配对自助法（10000 次，种子 0）。
用法：
  python scripts/reproduce_test.py
  python scripts/reproduce_test.py --check data/test_predictions.json   # 与存档预测逐题比对
"""
import argparse, json
import numpy as np
from scipy.special import expit

ARMS = ['no_model', 'base', 'gate', 'weights', 'rulelens']


def gate_factor(g, x, has, fam):
    if not has:
        return np.ones(len(fam))
    a = (np.asarray(x, np.float64)[None] - g['mean']) / g['std']
    p = np.column_stack([expit(a @ w + b) for w, b in zip(g['coef'], g['bias'])])
    gw = np.clip(p / g['prior'], .1, 1.)[0]
    return np.where(fam >= 0, gw[np.maximum(fam, 0)], 1.)


def ci(d, seed=0, B=10000):
    x = d[np.random.default_rng(seed).integers(0, len(d), (B, len(d)))].sum(1)
    return dict(net=int(d.sum()), lo=float(np.percentile(x, 2.5)), hi=float(np.percentile(x, 97.5)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default='data/test_cache.npz'); ap.add_argument('--models', default='data/models')
    ap.add_argument('--check', default=''); ap.add_argument('--out', default='results/test_reproduced.json'); a = ap.parse_args()
    z = np.load(a.cache, allow_pickle=False); attrs = z['attrs'].tolist(); fam = z['attr_family']
    W = json.load(open(f'{a.models}/weights_rulelens.json')); Wc = json.load(open(f'{a.models}/weights_no_model.json'))
    assert W['attrs'] == attrs and Wc['attrs'] == attrs, '权重的属性顺序与缓存不一致'
    w, wc = np.asarray(W['w']), np.asarray(Wc['w']); g = dict(np.load(f'{a.models}/gate_rulelens.npz'))
    N = len(z['ids']); P = {k: np.zeros(N, int) for k in ARMS}
    for i in range(N):
        if not z['complete'][i]:
            for k in ARMS: P[k][i] = z['fallback_answer'][i]
            continue
        U, UC = z['U'][i], z['U_classic'][i]; G = gate_factor(g, z['gate_feature'][i], z['has_feature'][i], fam)
        P['no_model'][i] = (UC @ wc).argmax(); P['base'][i] = U.sum(1).argmax(); P['gate'][i] = (U * G).sum(1).argmax()
        P['weights'][i] = (U @ w).argmax(); P['rulelens'][i] = ((U * G) @ w).argmax()
    ids = z['ids'].tolist()
    if a.check:
        ref = {r['id']: r['answers'] for r in json.load(open(a.check))}
        bad = sum(int(P[k][i] != ref[ids[i]][k]) for i in range(N) for k in ARMS)
        print('与存档预测不一致的题×组数：', bad)
    gold = z['gold']; sub = z['subset']
    groups = {'all': np.arange(N)}
    for s in ['VR_numerical', 'VR_attribute', 'VL_quantitative', 'VL_attribute']: groups[s] = np.where(sub == s)[0]
    R = {}
    for name, ix in groups.items():
        H = {k: (P[k][ix] == gold[ix]).astype(float) for k in ARMS}
        R[name] = dict(n=len(ix), correct={k: int(H[k].sum()) for k in ARMS}, acc={k: round(100 * H[k].mean(), 1) for k in ARMS},
                       reading=ci(H['weights'] - H['no_model']), gate=ci(H['rulelens'] - H['weights']),
                       total=ci(H['rulelens'] - H['no_model']), vs_base=ci(H['rulelens'] - H['base']))
        print(f"{name:16s} n={len(ix):3d}  " + '  '.join(f"{k}={R[name]['correct'][k]}" for k in ARMS)
              + f"  total={R[name]['total']['net']:+d} [{R[name]['total']['lo']:+.0f}, {R[name]['total']['hi']:+.0f}]")
    import os; os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(dict(pred=[dict(id=ids[i], answers={k: int(P[k][i]) for k in ARMS}) for i in range(N)], report=R), open(a.out, 'w'), ensure_ascii=False)


if __name__ == '__main__':
    main()
