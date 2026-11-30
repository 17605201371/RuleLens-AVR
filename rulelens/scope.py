import math
import cv2
import numpy as np
from . import skeleton as V


SOLID = 0.93


FCGEO = True


def frame_of(m, sw):
    """返回外框轮廓（N×2 的点）或 None。m：原始墨迹布尔图。"""
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    A = cv2.contourArea(c)
    if A < 400:
        return None
    hull = cv2.convexHull(c)
    if A / max(cv2.contourArea(hull), 1e-6) < SOLID:
        return None
    region = np.zeros(m.shape, np.uint8)
    cv2.drawContours(region, [c], -1, 1, thickness=-1)
    dist = cv2.distanceTransform(region, cv2.DIST_L2, 5)               # 区域内离轮廓的距离
    band = (region > 0) & (dist <= 1.5 * sw + 2)
    inner = (region > 0) & (dist > 2.5 * sw + 2)
    if band.sum() == 0 or (m & band).sum() / band.sum() < 0.5:         # 轮廓处应是一圈线
        return None
    if (m & inner).sum() < 30:                                         # 框里要有内容
        return None
    if (m & inner).sum() / max(inner.sum(), 1) > 0.5:                  # 框里大片涂黑：不是"框 + 线"
        return None
    return c[:, 0, :].astype(float), dist


def loose_frame(G, m, sw):
    """第二批属性（外框边数、框内线条）用的宽松外框：不要求凸、不要求框里有东西。
    先把挂在外面的不封闭线逐层剪掉（只留在圈上的分支），剩下部分的最外轮廓就是外框。
    分开的两个封闭图形、只在一点相碰的两块、整块涂黑：不可用。返回 (区域, 区域内到轮廓的距离) 或 None。"""
    # 相距 2.5 个线宽以内的结点当作同一个（四岔结点常被拆成两个挨着的结点，中间的短桥被丢掉）
    ns = list(G['nodes'])
    rep = {n: n for n in ns}

    def f(x):
        while rep[x] != x:
            x = rep[x]
        return x
    for i, u in enumerate(ns):
        for v in ns[i + 1:]:
            if math.dist(G['nodes'][u], G['nodes'][v]) <= 2.5 * sw:
                rep[f(u)] = f(v)
    brs = [dict(b, a=f(b['a']) if b['a'] not in (None, 'loop') else b['a'], b=f(b['b']) if b['b'] not in (None, 'loop') else b['b'],
                pa=b['a'], pb=b['b']) for b in G['branches']]
    alive = [True] * len(brs)
    deg = {}
    for b in brs:
        for e in (b['a'], b['b']):
            if e not in (None, 'loop'):
                deg[e] = deg.get(e, 0) + 1
    changed = True
    while changed:
        changed = False
        for k, b in enumerate(brs):
            if not alive[k] or b['a'] == 'loop':
                continue
            ends = (b['a'], b['b'])
            if any(e is None or deg[e] <= 1 for e in ends):
                alive[k] = False; changed = True
                for e in ends:
                    if e is not None:
                        deg[e] -= 1
    core = np.zeros(m.shape, np.uint8)
    t = max(2, int(round(sw)))
    for k, b in enumerate(brs):
        if alive[k]:
            P = [np.asarray(b['path'], float)]                         # 分支路径在结点附近是断开的：两端补到结点中心（再补到合并后的代表结点）
            if b['a'] not in (None, 'loop'):
                P.insert(0, np.asarray(G['nodes'][b['pa']], float)[None])
                P.insert(0, np.asarray(G['nodes'][b['a']], float)[None])
            if b['b'] not in (None, 'loop'):
                P.append(np.asarray(G['nodes'][b['pb']], float)[None])
                P.append(np.asarray(G['nodes'][b['b']], float)[None])
            P = np.round(np.concatenate(P)).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(core, [P], b['a'] == 'loop', 1, thickness=t)
    cs, _ = cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cs = sorted((c for c in cs if cv2.contourArea(c) >= 400), key=cv2.contourArea, reverse=True)
    if not cs:
        return None
    if len(cs) > 1 and cv2.contourArea(cs[1]) >= max(400, 0.05 * cv2.contourArea(cs[0])):
        return None                                                    # 两个分开的封闭图形
    region = np.zeros(m.shape, np.uint8)
    cv2.drawContours(region, [cs[0]], -1, 1, thickness=-1)
    dist = cv2.distanceTransform(region, cv2.DIST_L2, 5)
    n, _, st, _ = cv2.connectedComponentsWithStats((dist > 2 * sw).astype(np.uint8))
    if (st[1:, cv2.CC_STAT_AREA] >= 30).sum() >= 2:
        return None                                                    # 两块只在一点或一条细颈处相连
    inner = (region > 0) & (dist > 2.5 * sw + 2)
    if inner.sum() and (m & inner).sum() / inner.sum() > 0.5:
        return None                                                    # 框里大片涂黑
    return region > 0, dist


def _band(gray, dist, sw):
    """外框带宽：外框自己的线粗（区域内按到轮廓的距离分层，墨迹占比降到一半以下的那一层）+ 半个线宽。"""
    region = dist > 0
    th = sw
    ink = V.WP.cell_mask(gray)
    for t in range(1, int(6 * sw) + 4):
        ring = region & (dist > t - 1) & (dist <= t)
        if ring.sum() and ink[ring].mean() < 0.5:
            th = t
            break
    return th + 0.5 * sw + 2


def loose_lines(gray, out, fl, sw):
    """按宽松外框数第二批的三个属性。每一小段（两个结点或拐角之间）按位置分成外框上 / 框内 / 框外：
    外框边数 = 有外框小段的直线条数；框内直线、曲线 = 有框内或框外小段的线条数。
    一条直线一段在外框上、一段在框里时两边各算一条（与人工口径"拆分"一致）；框外伸出的线计入框内（人工口径 11-04）。"""
    region, dist = fl
    band = _band(gray, dist, sw)
    H, W = dist.shape

    def cls(p):
        x, y = int(round(p[0])), int(round(p[1]))
        if not (0 <= x < W and 0 <= y < H) or not region[y, x]:
            return 'o'
        return 'f' if dist[y, x] <= band else 'i'
    acc = {}                                       # (类, 直曲, 线) → 总长
    for path, kind, root in out['_segs']:
        P = np.asarray(path, float)
        if len(P) < 2:
            continue
        cs = [cls(p) for p in P[::max(1, len(P) // 20)]]
        ff, fo = cs.count('f') / len(cs), cs.count('o') / len(cs)
        ln = float(np.hypot(*(P[-1] - P[0])))                  # 弦长：像素路径逐步累加会被锯齿拉长
        where = 'f' if ff >= 0.8 else 'o' if fo >= 0.5 else 'i'
        acc[(where, kind, root)] = acc.get((where, kind, root), 0.0) + ln
    keep = {k for k, ln in acc.items() if ln >= MINLEN * sw}

    def n(wh, kind):
        return len({r for w, k, r in keep if w in wh and k == kind})
    return dict(frame_sides=n('f', 'S'), inner_lines=n('io', 'S'), inner_curves=n('io', 'C'), _frame_arcs=n('f', 'C'), _outer_lines=n('o', 'S'))


MINLEN = 1.5


LOOSE = False


def scope_attrs(gray, preds, key):
    from .local_crops import _load448
    G = V.graph_of(gray)
    C = V.candidates(G)
    J = V.judge_classical(G, C); J['_mode'] = 'pred'
    for grp in ('nodes', 'corners', 'pieces'):
        for c in C[grp]:
            v = preds.get(f"{key}|{c['id']}")
            if v:
                J[c['id']] = v
    m = V.WP.cell_mask(gray)
    fr = frame_of(m, G['sw'])
    fl = loose_frame(G, m, G['sw']) if LOOSE else None
    if fr is None and fl is None:
        return {}
    out = V.count_attrs(G, C, J)
    sw = G['sw']
    extra = loose_lines(gray, out, fl, sw) if fl is not None else {}
    if fr is None:
        return extra
    res = _strict(gray, G, out, fr, sw)
    if LOOSE:
        for k in ('frame_sides', 'inner_lines', 'inner_curves'):
            res.pop(k, None)
        res.update(extra)
    return res


def _strict(gray, G, out, fr, sw):
    """第一批属性（框上交点、框内交点）用严格外框；LOOSE=0 时第二批三个属性也在这里按 v4 算。"""
    _, dist = fr
    H, W = dist.shape

    def on_frame(p):
        x, y = int(round(p[0])), int(round(p[1]))
        if not (0 <= x < W and 0 <= y < H):
            return True
        return dist[y, x] <= 1.5 * sw + 3
    if FCGEO:
        # 框上交点只看几何和连接关系
        # 外框带宽：外框自己的线粗（区域内按到轮廓的距离分层，墨迹占比降到一半以下的那一层）+ 半个线宽
        region = dist > 0
        th = sw
        for t in range(1, int(6 * sw) + 4):
            ring = region & (dist > t - 1) & (dist <= t)
            if ring.sum() and V.WP.cell_mask(gray)[ring].mean() < 0.5:
                th = t
                break
        band = th + 0.5 * sw + 2

        def dd(p):
            x, y = int(round(p[0])), int(round(p[1]))
            if not (0 <= x < W and 0 <= y < H):
                return 0.0
            return float(dist[y, x])
        brs = G['branches']
        frame_br, deep, inc = [], [], {}
        for k, b in enumerate(brs):
            P = np.asarray(b['path'], float)
            ds = [dd(p) for p in P[::max(1, len(P) // 20)]]
            frame_br.append(np.mean([x <= band for x in ds]) >= 0.8)
            deep.append(max(ds) >= band + sw)                     # 真正伸进框内（离开外框带），毛刺不算
            for e in (b['a'], b['b']):
                if e not in (None, 'loop'):
                    inc.setdefault(e, []).append(k)
        onf = {nid: any(frame_br[k] for k in inc.get(nid, [])) or dd(p) <= band for nid, p in G['nodes'].items()}
        contact = [nid for nid in G['nodes'] if onf[nid] and any((not frame_br[k]) and deep[k] for k in inc.get(nid, []))]
        # 合并：一次相切的两头（计数层认出的切点区域）、以及相距 ≤ 3 个线宽的接触点算一个位置
        par = {n: n for n in contact}

        def f(x):
            while par[x] != x:
                x = par[x]
            return x
        for nid, *_ in out['_junc']:
            if isinstance(nid, str):
                u, v = [int(x) for x in nid[1:].split('_')]
                if u in par and v in par:
                    par[f(u)] = f(v)
        for a in range(len(contact)):
            for b in range(a + 1, len(contact)):
                if math.dist(G['nodes'][contact[a]], G['nodes'][contact[b]]) <= 3 * sw:
                    par[f(contact[a])] = f(contact[b])
        fc = len({f(n) for n in contact})
        ic = 0
        for nid, lab, k, kinds in out['_junc']:
            if isinstance(nid, str):
                u, v = [int(x) for x in nid[1:].split('_')]
                ic += not (onf.get(u) or onf.get(v))
            elif not onf.get(nid, False):
                ic += 1
        for (br, i), kinds in out['_corners']:
            if dd(G['branches'][br]['path'][i]) > band:
                ic += 1
        chains = {}
        for path, kind, root in out['_segs']:
            P = np.asarray(path, float)
            if len(P) == 0:
                continue
            c = chains.setdefault(root, [kind, 0, 0])
            ds = [dd(p) for p in P[::max(1, len(P) // 20)]]
            c[1] += sum(x <= band for x in ds); c[2] += len(ds)
        fs = il = icv = 0
        for root, (kind, on, n) in chains.items():
            if n and on / n >= 0.8:
                fs += kind == 'S'
            elif kind == 'S':
                il += 1
            else:
                icv += 1
        return dict(frame_contacts=fc, inner_cross=ic, frame_sides=fs, inner_lines=il, inner_curves=icv)
    fc = ic = 0
    for nid, lab, k, kinds in out['_junc']:
        if isinstance(nid, str):                         # 切点区域 't{u}_{v}'：取两个结点的中点
            u, v = [int(x) for x in nid[1:].split('_')]
            p = tuple((np.asarray(G['nodes'][u]) + np.asarray(G['nodes'][v])) / 2)
        else:
            p = G['nodes'][nid]
        if on_frame(p):
            fc += 1
        else:
            ic += 1
    for (br, i), kinds in out['_corners']:
        p = G['branches'][br]['path'][i]
        if not on_frame(p):
            ic += 1
    return dict(frame_contacts=fc, inner_cross=ic)
