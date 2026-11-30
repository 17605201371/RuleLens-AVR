import math
from collections import Counter
import cv2
import numpy as np
from . import scene_graph as S
from . import pixel as WP


def same_shape(a, b, thr=0.12):
    """两块区域外轮廓形状相同（不管大小和方向）。"""
    ca, cb = S._contour(a), S._contour(b)
    if ca is None or cb is None or len(ca) < 8 or len(cb) < 8:
        return False
    return cv2.matchShapes(ca, cb, cv2.CONTOURS_MATCH_I1, 0) < thr


def _fill(m):
    """把墨迹的外轮廓填满。"""
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    r = np.zeros(m.shape, np.uint8)
    cv2.drawContours(r, cs, -1, 1, -1)
    return r.astype(bool)


def open_of(m):
    """开放的线头数，不靠骨架：闭合图形的每段线都贴着某个封闭面，离所有封闭面都远的细线段就是开放的部分。"""
    dt = WP._dt(m)
    lw = float(min(14.0, max(3.0, 2 * np.percentile(dt[m], 75))))
    F, _ = S.faces(m)
    r = max(1, int(round(0.8 * lw)))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    solid = cv2.dilate(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, ker), np.ones((5, 5), np.uint8)).astype(bool)
    thin = m & ~solid
    if not thin.any():
        return 0
    if F:
        fm = np.zeros(m.shape, bool)
        for f in F:
            fm |= f['mask']
        d = cv2.distanceTransform((~fm).astype(np.uint8), cv2.DIST_L2, 3)
        far = thin & (d > lw + 2)
    else:
        far = thin
    n, lab, st, _ = cv2.connectedComponentsWithStats(far.astype(np.uint8), connectivity=8)
    return int(sum(st[k, 4] >= 1.5 * lw * lw for k in range(1, n)))


def scene3(gray, G, C, J):
    m = WP.cell_mask(gray)
    if m.sum() < 20:
        return {}
    sw = float(G['sw'])
    dt = WP._dt(m)
    F, flab = S.faces(m)
    Pt = S.parts(m, sw, dt)
    o = {}
    # 开闭：度为 1 的结点。落在涂黑块里的不算
    deg = Counter()
    for b in G['branches']:
        deg[b['a']] += 1
        deg[b['b']] += 1
    H, W = m.shape
    ends = open_of(m)
    o['n_ends'] = ends
    o['open_type'] = 'closed' if ends == 0 else 'open'
    # 黑白面积
    r = max(1, int(round(0.8 * sw)))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    K = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, ker).astype(bool)
    kb = int(K.sum())
    wa = sum(f['area'] for f in F)
    if kb + wa > 0 and kb > 0:
        o['k_frac8'] = int(round(8 * kb / (kb + wa)))
        if wa > 0:
            o['bw_ratio'] = max(-6, min(6, int(round(kb / wa)) if kb >= wa else -int(round(wa / kb))))
    if kb > 0:
        ker2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(1.5 * sw) + 1,) * 2)
        Kc = cv2.morphologyEx(K.astype(np.uint8), cv2.MORPH_CLOSE, ker2)
        o['k_conn'] = cv2.connectedComponents(Kc, connectivity=4)[0] - 1
        nK = cv2.connectedComponents(K.astype(np.uint8), connectivity=8)[0] - 1
        Ke = cv2.erode(K.astype(np.uint8), np.ones((5, 5), np.uint8))
        nE = cv2.connectedComponents(Ke, connectivity=8)[0] - 1
        o['k_ptouch'] = max(0, nE - nK)
    # 面的形状比较
    outer = _fill(m)
    if F:
        big, small = max(F, key=lambda f: f['area']), min(F, key=lambda f: f['area'])
        if len(F) >= 2:
            o['fmm_same'] = int(same_shape(big['mask'], small['mask']))
        o['fmin_frame'] = int(same_shape(small['mask'], outer))
        o['n_like_frame'] = sum(same_shape(f['mask'], outer) for f in F)
        o['n_like_max'] = sum(same_shape(f['mask'], big['mask']) for f in F)
    # 不限部件或面的形状计数：面算一次，涂黑的部件再算一次
    cf = [f['cl'] for f in F]
    sol = [p['cl'] for p in Pt if p['solid']]
    o.update(all_n3=cf.count(3) + sol.count(3), all_n4=cf.count(4) + sol.count(4), all_round=cf.count('round') + sol.count('round'))
    cur = [S.curvy_of(f['mask']) for f in F]
    o.update(f_curved=cur.count('C'), f_mixed=cur.count('M'))
    # 有向分区差
    core = (dt >= max(2.5, WP.CORE * sw)).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(core, connectivity=8)
    ys, xs = np.nonzero(m)
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    bl = [cen[i] for i in range(1, n) if st[i, 4] >= 4]
    M = WP.ball_grid(m, sw)
    if M is not None:
        M = np.asarray(M)
        w2, h2 = M.shape[1] / 2 - 0.5, M.shape[0] / 2 - 0.5
        yy, xx = np.nonzero(M == 1)
        o.update(bl_lr_s=int((xx < w2).sum()) - int((xx > w2).sum()), bl_tb_s=int((yy < h2).sum()) - int((yy > h2).sum()))
    elif bl:
        o.update(bl_lr_s=sum(p[0] < cx for p in bl) - sum(p[0] >= cx for p in bl), bl_tb_s=sum(p[1] < cy for p in bl) - sum(p[1] >= cy for p in bl))
    # 局部对称
    wht = WP.hole_mask(m)
    for nm, mk in (('w', wht), ('k', K)):
        if mk.sum() >= 20:
            s = WP.sym_of(mk)
            o[f'sym_axes_{nm}'] = s['sym_axes']
    so = WP.sym_of(outer)
    o['sym_axes_o'] = so['sym_axes']
    o['sym_type_o'] = so['sym_type']
    y0, y1 = ys.min(), ys.max()
    mid = (y0 + y1) // 2
    for nm, sl in (('top', np.s_[:mid, :]), ('bot', np.s_[mid + 1:, :])):
        mk = np.zeros_like(m)
        mk[sl] = m[sl]
        if mk.sum() >= 20:
            o[f'sym_type_{nm}'] = WP.sym_of(mk)['sym_type']
    # 线：等长、平行组
    segs = S.straight_segs(G, C, J)
    if segs:
        lens = [math.dist(p, q) for p, q in segs]
        o['l_eq_max'] = max(Counter(int(round(math.log2(max(v, 1)) * 8)) for v in lens).values())
    Ls = S.lines(G, C, J)
    if Ls:
        o['l_par_max'] = max(Counter(int(((t + 7.5) % 180) // 15) for t, _ in Ls).values())
    hull = cv2.convexHull(np.column_stack([xs, ys]).astype(np.int32))
    o['convex'] = int(outer.sum() / max(cv2.contourArea(hull), 1.0) >= 0.96)
    # 单轴和结点、线的关系
    from .sym_axes import axes_from_mask
    rr = axes_from_mask(m, n_pts=1500, shift_step=2, return_angles=True)
    k_ax, angs = rr if isinstance(rr, tuple) else (rr, [])
    if k_ax == 1 and angs:
        a = math.radians(angs[0] % 180)
        cx0, cy0 = xs.mean(), ys.mean()
        dist = lambda p: abs((p[0] - cx0) * math.sin(a) - (p[1] - cy0) * math.cos(a))
        o['ax_cross'] = sum(deg[k] >= 4 and dist(p) <= 1.2 * sw for k, p in G['nodes'].items())
        o['ax_cross3'] = sum(deg[k] >= 3 and dist(p) <= 1.2 * sw for k, p in G['nodes'].items())
        ts = np.arange(-1.5 * max(H, W), 1.5 * max(H, W), 1.0)
        X = np.round(cx0 + ts * math.cos(a)).astype(int)
        Y = np.round(cy0 + ts * math.sin(a)).astype(int)
        ok = (X >= xs.min()) & (X <= xs.max()) & (Y >= y0) & (Y <= y1)
        if ok.sum() > 5:
            o['ax_on_line'] = int(m[Y[ok], X[ok]].mean() > 0.6)
        at = angs[0] % 180
        o['ax_perp'] = sum(min(abs(((t - at) % 180) - 90), 180) < 8 for t, _ in Ls)
    return o


def _desc(m):
    """一个部件的形状描述：去掉位置，长边放到 32。"""
    ys, xs = np.nonzero(m)
    c = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)
    s = 32 / max(c.shape)
    r = cv2.resize(c, (max(1, round(c.shape[1] * s)), max(1, round(c.shape[0] * s))), interpolation=cv2.INTER_AREA) > 0.3
    o = np.zeros((36, 36), bool)
    y, x = (36 - r.shape[0]) // 2, (36 - r.shape[1]) // 2
    o[y:y + r.shape[0], x:x + r.shape[1]] = r
    return o, max(c.shape)


def _same(a, b):
    k = np.ones((3, 3), np.uint8)
    da, db = cv2.dilate(a.astype(np.uint8), k).astype(bool), cv2.dilate(b.astype(np.uint8), k).astype(bool)
    return ((a & db).sum() / max(a.sum(), 1) + (b & da).sum() / max(b.sum(), 1)) / 2 >= 0.85


WEIGHT = (2, 3, 4)


PAIRS = ((0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1))


def elements(masks):
    """masks：{格位: 墨迹}。部件按形状聚成题内的元素种类，种类按总数排序。"""
    ex = []          # (描述, 大小)
    per = {}
    for pos, m in masks.items():
        n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        ids = []
        for k in range(1, n):
            if st[k, 4] < WP.MIN_INK:
                continue
            d, size = _desc(lab == k)
            for i, (e, s) in enumerate(ex):
                if abs(math.log2(size / s)) < 0.6 and _same(d, e):
                    ids.append(i)
                    break
            else:
                ex.append((d, size))
                ids.append(len(ex) - 1)
        per[pos] = ids
    tot = Counter(i for v in per.values() for i in v)
    rank = {k: r for r, (k, _) in enumerate(tot.most_common())}
    out = {}
    for pos, ids in per.items():
        c = Counter(rank[i] for i in ids)
        n = [c.get(i, 0) for i in range(4)]
        o = {f'el_{i}': n[i] for i in range(4)}
        vals = list(c.values())
        o.update(el_kinds=len(c), el_max=max(vals, default=0), el_once=vals.count(1), el_twice=vals.count(2), el_thrice=vals.count(3))
        for i, j in ((0, 1), (0, 2), (1, 2)):
            o[f'eld_{i}{j}'] = n[i] - n[j]
        for i, j in PAIRS:
            for w in WEIGHT:
                o[f'elw_{i}{j}_{w}'] = w * n[i] + n[j]
        out[pos] = o
    return out
