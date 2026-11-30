import math
from collections import Counter
from collections import defaultdict
import cv2
import numpy as np
from . import pixel as WP


NUM = ['f_max_sides', 'f_min_sides', 'f_same', 'f_n3', 'f_n4', 'f_n5', 'f_n6', 'f_nround', 'f_kinds',
       'c_n3', 'c_n4', 'c_n5', 'c_n6', 'c_nround', 'c_nstar', 'c_nsolid', 'c_nclosed', 'c_nopen', 'c_kinds', 'c_inner', 'c_outer',
       'l_h', 'l_v', 'l_d', 'l_dirs', 'l_par', 'bl_lr', 'bl_tb', 'bw_sum', 'bw_diff',
       # 第二版
       'f_d34', 'f_nstraight', 'f_same_max', 'c_same_max', 'l_hv', 'e_int', 'e_int_s', 'e_int_c', 'f_maxdeg', 'f_deg_sides', 'k_adj',
       'ax_faces', 'ax_black', 'ax_nodes', 'k_clusters', 'w_clusters', 'bw_sign', 'fs_p_blk']


CAT = ['sym_angle_w', 'sym_angle_k', 'f_max_symang', 'f_max_curvy', 'f_min_curvy', 'f_max_symtype', 'pp_axis']


CYC = ['sym_angle_w', 'sym_angle_k', 'f_max_symang']


def _contour(mask):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(cs, key=cv2.contourArea) if cs else None


def shape_of(mask):
    """一块区域的外轮廓 → (边数, 类别)。圆形类边数记 0。"""
    c = _contour(mask)
    if c is None or len(c) < 8:
        return None, None
    A, P = cv2.contourArea(c), cv2.arcLength(c, True)
    if A < 12 or P < 12:
        return None, None
    ap = cv2.approxPolyDP(c, max(2.5, 0.02 * P), True)
    n = len(ap)
    _, r = cv2.minEnclosingCircle(c)
    fill = A / max(math.pi * r * r, 1e-6)
    solid = A / max(cv2.contourArea(cv2.convexHull(c)), 1e-6)
    if solid < 0.75 and 8 <= n <= 14:
        return n, 'star'
    if (fill >= 0.86 and n >= 6) or n >= 10:
        return 0, 'round'
    return n, (n if n <= 6 else 'many')


def curvy_of(mask):
    """一块区域的边界：S 全直、C 全曲、M 混合。按多边形逼近的每条边看轮廓偏离。"""
    c = _contour(mask)
    if c is None or len(c) < 8:
        return None
    P = cv2.arcLength(c, True)
    ap = cv2.approxPolyDP(c, max(2.5, 0.02 * P), True)[:, 0, :].astype(float)
    if len(ap) >= 10:
        return 'C'
    pts = c[:, 0, :].astype(float)
    idx = [int(np.argmin(((pts - v) ** 2).sum(1))) for v in ap]
    bent = []
    for i in range(len(idx)):
        a, b = idx[i], idx[(i + 1) % len(idx)]
        seg = pts[a:b + 1] if a <= b else np.vstack([pts[a:], pts[:b + 1]])
        p, q = ap[i], ap[(i + 1) % len(ap)]
        L = max(np.hypot(*(q - p)), 1.0)
        d = q - p
        dev = np.abs(d[0] * (seg[:, 1] - p[1]) - d[1] * (seg[:, 0] - p[0])).max() / L if len(seg) > 2 else 0.0
        bent.append(dev > max(2.0, 0.05 * L))
    return 'C' if all(bent) else 'M' if any(bent) else 'S'


def faces(m):
    white = np.pad(~m, 1, constant_values=True).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(white, connectivity=4)
    outer = set(lab[0, :].tolist()) | set(lab[-1, :].tolist()) | set(lab[:, 0].tolist()) | set(lab[:, -1].tolist())
    out = []
    for k in range(1, n):
        if k in outer or st[k, 4] < WP.MIN_HOLE:
            continue
        mk = (lab == k)[1:-1, 1:-1]
        s, cl = shape_of(mk)
        if cl is not None:
            out.append(dict(id=k, area=int(st[k, 4]), sides=s, cl=cl, mask=mk))
    return out, lab[1:-1, 1:-1]


def _key(cl, area, extra=None):
    return (cl, int(round(math.log2(max(area, 1)) * 2)), extra)


def seg_paths(G, C, J):
    """骨架按拐角判断切开后的每一段：(路径, 是否直线)。"""
    from collections import defaultdict
    by = defaultdict(list)
    for c in C['corners']:
        if J.get(c['id']) == 'C':
            by[c['br']].append(c)
    pb = defaultdict(list)
    for s in C['pieces']:
        pb[s['br']].append(s)
    out = []
    for k, b in enumerate(G['branches']):
        cuts = sorted({c['i'] for c in by[k]} - {0})
        bounds = [0] + cuts + [len(b['path']) - 1]
        for j in range(len(bounds) - 1):
            lo, hi = bounds[j], bounds[j + 1]
            votes = [J.get(s['id'], 'A') for s in pb[k] if lo <= (s['lo'] + s['hi']) / 2 <= hi]
            out.append((b['path'][lo:hi + 1], not (votes and sum(v == 'B' for v in votes) * 2 >= len(votes))))
    return out


def side_faces(path, m, lab, sw, ids):
    """一段线中点两侧最先碰到的白色区域；不是面就是 0。"""
    if len(path) < 5:
        return None
    i = len(path) // 2
    k = max(2, len(path) // 6)
    p, a, b = path[i], path[max(0, i - k)], path[min(len(path) - 1, i + k)]
    d = np.array(b, float) - np.array(a, float)
    n = np.hypot(*d)
    if n < 1e-6:
        return None
    nx, ny = -d[1] / n, d[0] / n
    H, W = m.shape
    res = []
    for sgn in (1, -1):
        got = 0
        for t in np.arange(1.0, 1.5 * sw + 6, 1.0):
            x, y = int(round(p[0] + sgn * t * nx)), int(round(p[1] + sgn * t * ny))
            if not (0 <= x < W and 0 <= y < H):
                break
            if not m[y, x]:
                got = int(lab[y, x]) if int(lab[y, x]) in ids else 0
                break
        res.append(got)
    return res


def parts(m, sw, dt):
    n, lab, st, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    core = dt >= max(2.5, WP.CORE * sw)
    out = []
    for k in range(1, n):
        if st[k, 4] < WP.MIN_INK:
            continue
        pm = lab == k
        fill = cv2.morphologyEx(pm.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        s, cl = shape_of(fill)
        solid = core[pm].mean() >= 0.25
        out.append(dict(mask=pm, bbox=tuple(st[k, :4]), cen=tuple(cen[k]), cl=cl, solid=bool(solid), hole=WP.holes(pm) > 0))
    return out


def straight_segs(G, C, J):
    """骨架按拐角判断切开后的直线段端点，切法和 vec_cells.count_attrs 相同。"""
    from collections import defaultdict
    from . import skeleton as V
    sw = G['sw']
    by = defaultdict(list)
    for c in C['corners']:
        if J.get(c['id']) == 'C':
            by[c['br']].append(c)
    pb = defaultdict(list)
    for s in C['pieces']:
        pb[s['br']].append(s)
    out = []
    for k, b in enumerate(G['branches']):
        cuts = sorted({c['i'] for c in by[k]} - {0})
        bounds = [0] + cuts + [len(b['path']) - 1]
        for j in range(len(bounds) - 1):
            lo, hi = bounds[j], bounds[j + 1]
            votes = [J.get(s['id'], 'A') for s in pb[k] if lo <= (s['lo'] + s['hi']) / 2 <= hi]
            if votes and sum(v == 'B' for v in votes) * 2 >= len(votes):
                continue
            p, q = b['path'][lo], b['path'][hi]
            if math.dist(p, q) >= 2.5 * sw:
                out.append((tuple(p), tuple(q)))
    return out


def lines(G, C, J):
    """共线的线段合并成一条，返回 [(角度, 偏移)]。"""
    sw = G['sw']
    L = []
    for p, q in straight_segs(G, C, J):
        th = math.degrees(math.atan2(q[1] - p[1], q[0] - p[0])) % 180
        t = math.radians(th)
        rho = p[0] * math.sin(t) - p[1] * math.cos(t)
        for g in L:
            d = abs(g[0] - th)
            if min(d, 180 - d) < 6 and abs(g[1] - rho) < 1.5 * sw:
                break
        else:
            L.append((th, rho))
    return L


def scene(gray, G, C, J):
    m = WP.cell_mask(gray)
    if m.sum() < 20:
        return {}
    sw = float(G['sw'])
    dt = WP._dt(m)
    F, flab = faces(m)
    Pt = parts(m, sw, dt)
    o = {}
    if F:
        by = sorted(F, key=lambda f: f['area'])
        o.update(f_max_sides=by[-1]['sides'], f_min_sides=by[0]['sides'])
        if len(F) >= 2:
            o['f_same'] = int(by[-1]['sides'] == by[0]['sides'])
    cf = [f['cl'] for f in F]
    o.update(f_n3=cf.count(3), f_n4=cf.count(4), f_n5=cf.count(5), f_n6=cf.count(6), f_nround=cf.count('round'), f_kinds=len(set(cf)))
    cp = [p['cl'] for p in Pt]
    o.update(c_n3=cp.count(3), c_n4=cp.count(4), c_n5=cp.count(5), c_n6=cp.count(6), c_nround=cp.count('round'), c_nstar=cp.count('star'),
             c_nsolid=sum(p['solid'] for p in Pt), c_nclosed=sum(p['solid'] or p['hole'] for p in Pt), c_nopen=sum(not (p['solid'] or p['hole']) for p in Pt),
             c_kinds=len({(p['cl'], p['solid']) for p in Pt}))
    inner = 0
    for a in Pt:
        x, y = int(a['cen'][0]), int(a['cen'][1])
        for b in Pt:
            if b is a:
                continue
            bx, by_, bw, bh = b['bbox']
            ax, ay, aw_, ah = a['bbox']
            if bx < ax and by_ < ay and bx + bw > ax + aw_ and by_ + bh > ay + ah:
                inner += 1
                break
    o.update(c_inner=inner, c_outer=len(Pt) - inner)
    # 第二版：选中部分上的属性、同形个数、面邻接图
    o['f_d34'] = o['f_n3'] - o['f_n4']
    cur = {f['id']: curvy_of(f['mask']) for f in F}
    o['f_nstraight'] = sum(v == 'S' for v in cur.values())
    if F:
        big, small = max(F, key=lambda f: f['area']), min(F, key=lambda f: f['area'])
        if cur[big['id']]:
            o['f_max_curvy'] = cur[big['id']]
        if cur[small['id']]:
            o['f_min_curvy'] = cur[small['id']]
        sb = WP.sym_of(big['mask'])
        o['f_max_symtype'] = sb['sym_type']
        if 'sym_angle' in sb:
            o['f_max_symang'] = sb['sym_angle']
        o['f_same_max'] = max(Counter(_key(f['cl'], f['area']) for f in F).values())
    if Pt:
        o['c_same_max'] = max(Counter(_key(p['cl'], int(p['mask'].sum()), p['solid']) for p in Pt).values())
    ids = {f['id'] for f in F}
    e_s = e_c = 0
    deg = defaultdict(set)
    for path, straight in seg_paths(G, C, J):
        sd = side_faces(path, m, flab, sw, ids)
        if sd and sd[0] and sd[1] and sd[0] != sd[1]:
            e_s += straight
            e_c += not straight
            deg[sd[0]].add(sd[1]); deg[sd[1]].add(sd[0])
    o.update(e_int=e_s + e_c, e_int_s=e_s, e_int_c=e_c, f_maxdeg=max((len(v) for v in deg.values()), default=0))
    if deg:
        hub = max(deg, key=lambda k: (len(deg[k]), -next(f['area'] for f in F if f['id'] == k)))
        o['f_deg_sides'] = next(f['sides'] for f in F if f['id'] == hub)
    # 对称轴和对象的关系（只看单轴）
    from .sym_axes import axes_from_mask
    r = axes_from_mask(m, n_pts=1500, shift_step=2, return_angles=True)
    k_ax, angs = r if isinstance(r, tuple) else (r, [])
    core0 = (dt >= max(2.5, WP.CORE * sw)).astype(np.uint8)
    n0, lab0 = cv2.connectedComponents(core0, connectivity=8)
    if k_ax == 1 and angs:
        a = math.radians(angs[0] % 180)
        yy, xx = np.nonzero(m)
        cx0, cy0 = xx.mean(), yy.mean()
        H, W = m.shape
        ts = np.arange(-1.5 * max(H, W), 1.5 * max(H, W), 1.0)
        X = np.round(cx0 + ts * math.cos(a)).astype(int); Y = np.round(cy0 + ts * math.sin(a)).astype(int)
        ok = (X >= 0) & (X < W) & (Y >= 0) & (Y < H)
        X, Y = X[ok], Y[ok]
        o['ax_faces'] = len(set(flab[Y, X].tolist()) & ids)
        o['ax_black'] = len(set(lab0[Y, X].tolist()) - {0})
        o['ax_nodes'] = sum(abs((p[0] - cx0) * math.sin(a) - (p[1] - cy0) * math.cos(a)) <= 1.2 * sw for p in G['nodes'].values())
    # 两个部件的对称轴夹角
    if len(Pt) == 2:
        an = []
        for p in Pt:
            q = axes_from_mask(p['mask'], n_pts=800, shift_step=2, return_angles=True)
            kk, aa = q if isinstance(q, tuple) else (q, [])
            an.append(aa[0] % 180 if kk == 1 and aa else None)
        if None in an:
            o['pp_axis'] = 'none'
        else:
            d = abs(an[0] - an[1]); d = min(d, 180 - d)
            o['pp_axis'] = 'par' if d < 10 else 'perp' if d > 80 else 'obl'
    # 黑块相邻的面数
    if n0 > 1:
        best = 0
        for i in range(1, n0):
            b0 = (lab0 == i).astype(np.uint8)
            if b0.sum() < 4:
                continue
            rr = int(dt[lab0 == i].max() + 4)
            near = cv2.dilate(b0, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rr + 1, 2 * rr + 1))).astype(bool)
            best = max(best, len(set(flab[near].tolist()) & ids))
        o['k_adj'] = best
    M = WP.ball_grid(m, sw)
    if M is not None:
        M = np.asarray(M)
        o['k_clusters'] = cv2.connectedComponents((M == 1).astype(np.uint8), connectivity=4)[0] - 1
        o['w_clusters'] = cv2.connectedComponents((M == 0).astype(np.uint8), connectivity=4)[0] - 1
    Ls = lines(G, C, J)
    h = sum(min(t, 180 - t) < 10 for t, _ in Ls)
    v = sum(abs(t - 90) < 10 for t, _ in Ls)
    bins = [int(((t + 7.5) % 180) // 15) for t, _ in Ls]
    cb = Counter(bins)
    o.update(l_h=h, l_v=v, l_hv=h + v, l_d=len(Ls) - h - v, l_dirs=len(cb), l_par=sum(c >= 2 for c in cb.values()))
    core = (dt >= max(2.5, WP.CORE * sw)).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(core, connectivity=8)
    ys, xs = np.nonzero(m)
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    bl = [cen[i] for i in range(1, n) if st[i, 4] >= 4]
    if M is not None:
        w2 = M.shape[1] / 2 - 0.5; h2 = M.shape[0] / 2 - 0.5
        yy2, xx2 = np.nonzero(M == 1)
        o.update(bl_lr=abs(int((xx2 < w2).sum()) - int((xx2 > w2).sum())), bl_tb=abs(int((yy2 < h2).sum()) - int((yy2 > h2).sum())))
    elif bl:
        o.update(bl_lr=abs(sum(p[0] < cx for p in bl) - sum(p[0] >= cx for p in bl)), bl_tb=abs(sum(p[1] < cy for p in bl) - sum(p[1] >= cy for p in bl)))
    wht = WP.hole_mask(m)
    masks = [('sym_angle_w', wht)]
    if bl:
        r = max(1, int(round(0.8 * sw)))
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        masks.append(('sym_angle_k', cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, ker).astype(bool)))
    for nm, mk in masks:
        if mk.sum() >= 20:
            s = WP.sym_of(mk)
            if 'sym_angle' in s:
                o[nm] = s['sym_angle']
    return o
