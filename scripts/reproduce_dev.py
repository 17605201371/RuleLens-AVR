"""开发集交叉验证复现（论文 5.2 节表 5、附录表 I4 公开标签门控；不含附录表 I3 的分族拆解）。

只读 data/dev_cache.npz（1307 道开发题的求解输入：各选项×属性的规律质量、门控特征、门控标签、分折、答案），
不需要原图、读数或 GPU。算法与论文一致：
  - 属性权重 w_a = exp(θ_a)，θ_a ∈ [−4.6, 1]，最小化正确选项负对数似然 + 1e-3·‖θ‖²（Adam，300 步），20 次自助重采样后在对数空间平均；
  - 门控：8 个属性族各一个 L2 正则逻辑回归，g = clip(p/π, 0.1, 1)；没有门控特征的题取 1；
  - 五组：无模型（经典读数＋权重）、基础、门控、权重、RuleLens；3 套五折，每折重训权重与门控。
用法：
  python scripts/reproduce_dev.py                     # 五组交叉验证
  python scripts/reproduce_dev.py --public-gate       # 另算只用解析映射标签（418 题）的门控
  python scripts/reproduce_dev.py --check data/dev_cv_predictions.json   # 与存档预测逐题比对
"""
import argparse, json
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit

ARMS = ['no_model', 'base', 'gate', 'weights', 'rulelens']


def fit_weights(U, nl, idx, y, lam=1e-3, steps=300):
    s = torch.tensor(U[idx]); n = torch.tensor(nl[idx])[:, None]; t = torch.tensor(y)
    a = torch.zeros(U.shape[2], dtype=torch.float64, requires_grad=True); op = torch.optim.Adam([a], lr=.05)
    f = lambda p: p.clamp(-4.6, 1.)
    for _ in range(steps):
        op.zero_grad(); v = (s @ torch.exp(f(a))) + n; pr = v / v.sum(1, keepdim=True)
        loss = -torch.log(pr.gather(1, t[:, None]) + 1e-12).mean() + lam * (a ** 2).sum()
        loss.backward(); op.step()
    return f(a.detach()).numpy()


def bag(U, nl, idx, y, seed, n_boot=20):
    r = np.random.default_rng(seed); L = []
    for _ in range(n_boot):
        k = r.integers(0, len(idx), len(idx)); L.append(fit_weights(U, nl, idx[k], y[k]))
    return np.exp(np.mean(L, 0))


def fit_gate(x, y):
    mean = x.mean(0); std = x.std(0); std = np.where(std < 1e-8, 1., std); a = (x - mean) / std
    prior = (y.sum(0) + 1) / (len(y) + 2); coef, bias = [], []
    for j in range(y.shape[1]):
        t = np.ascontiguousarray(y[:, j])
        if len(np.unique(t)) < 2:
            coef.append(np.zeros(x.shape[1])); bias.append(float(np.log(prior[j] / (1 - prior[j])))); continue
        def fun(w):
            z = a @ w[:-1] + w[-1]; p = expit(z)
            return (np.logaddexp(0, z).sum() - t @ z + 50 * np.dot(w[:-1], w[:-1]),
                    np.r_[a.T @ (p - t) + 100 * w[:-1], (p - t).sum()])
        res = minimize(fun, np.zeros(a.shape[1] + 1), jac=True, method='L-BFGS-B', options={'maxiter': 3000, 'ftol': 1e-10})
        assert res.success, '门控拟合未收敛：' + str(res.message)
        coef.append(res.x[:-1]); bias.append(res.x[-1])
    return dict(mean=mean, std=std, coef=np.stack(coef), bias=np.array(bias), prior=prior)


def apply_gate(g, X, has, fam):
    a = (X - g['mean']) / g['std']; p = np.column_stack([expit(a @ w + b) for w, b in zip(g['coef'], g['bias'])])
    gw = np.clip(p / g['prior'], .1, 1.)
    G = np.where(fam[None, :] >= 0, gw[:, np.maximum(fam, 0)], 1.); G[~has] = 1.
    return G


def paired_ci(C, a, b, seed=0, B=10000):
    d = C[a].mean(0) - C[b].mean(0); x = d[np.random.default_rng(seed).integers(0, len(d), (B, len(d)))].sum(1)
    return dict(diff=round(float(d.sum()), 1), lo=round(float(np.percentile(x, 2.5)), 1), hi=round(float(np.percentile(x, 97.5)), 1))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--cache', default='data/dev_cache.npz')
    ap.add_argument('--public-gate', action='store_true'); ap.add_argument('--check', default='')
    ap.add_argument('--out', default='results/dev_cv_reproduced.json'); a = ap.parse_args()
    z = np.load(a.cache, allow_pickle=False)
    U, nl, UC, nc, gold, FO = z['U'], z['null'], z['U_classic'], z['null_classic'], z['gold'], z['folds']
    X, has, fam = z['gate_feature'], z['has_feature'], z['attr_family']
    Y, M = (z['gate_label_parse'], z['gate_label_parse_mask']) if a.public_gate else (z['gate_label_all'], z['gate_label_all_mask'])
    N = len(gold); pred = {k: np.full((3, N), -1, int) for k in ARMS}
    for s in range(3):
        for k in range(5):
            tr = FO[:, s] != k; te = np.where(~tr)[0]; tri = np.where(tr)[0]
            G = apply_gate(fit_gate(X[tr & M], Y[tr & M]), X[te], has[te], fam)
            w = bag(U, nl, tri, gold[tri], 1000 * s + k); wc = bag(UC, nc, tri, gold[tri], 1000 * s + k + 500)
            pred['no_model'][s, te] = (UC[te] @ wc).argmax(1); pred['base'][s, te] = U[te].sum(2).argmax(1)
            pred['gate'][s, te] = (U[te] * G[:, None, :]).sum(2).argmax(1); pred['weights'][s, te] = (U[te] @ w).argmax(1)
            pred['rulelens'][s, te] = ((U[te] * G[:, None, :]) @ w).argmax(1)
        print(f'split {s} done', flush=True)
    C = {k: (pred[k] == gold[None]).astype(float) for k in ARMS}
    R = dict(n=N, gate_labels=int(M.sum()), correct={k: round(float(C[k].sum(1).mean()), 1) for k in ARMS},
             total=paired_ci(C, 'rulelens', 'no_model'), reading=paired_ci(C, 'weights', 'no_model'),
             gate=paired_ci(C, 'rulelens', 'weights'), vs_base=paired_ci(C, 'rulelens', 'base'))
    print(json.dumps(R, ensure_ascii=False, indent=1))
    if a.check:
        ref = json.load(open(a.check)); ids = z['ids'].tolist(); bad = 0
        for k in ARMS:
            if k not in ref['pred']: continue
            r = np.array(ref['pred'][k]); bad += int((r != pred[k]).sum())
        print('与存档预测不一致的格数：', bad)
    import os; os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(dict(ids=z['ids'].tolist(), pred={k: v.tolist() for k, v in pred.items()}, report=R), open(a.out, 'w'), ensure_ascii=False)


if __name__ == '__main__':
    main()
