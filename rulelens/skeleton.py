import math
from collections import defaultdict
import cv2
import numpy as np
from . import thin_gh as thin_gh
from . import pixel as WP


WP.thin = thin_gh.thin_gh


STRUCT = ['lines', 'curves', 'cl_cross', 'crossings_gk', 'right', 'tangents', 'curvy']


CORNER_TURN = 35.0


CURVE_DEV = 0.045


PASS_DEG = 25.0


HOLLOW = True


DOTS = True


LOOPFIX = True


CMAP = 'C'


RTOL = 6.0


COCIRC = True


COC_EACH = False


COC_TOL = 0.25


COC_MINLEN = 1.0


SMALLLOOP = True


SMALLLOOP_AREA = 3.0


PAIRMODE = ''


FFIX = True


CHAINCURVE = False


CHAINCURVE_DEV = 0.06


PASS_DEG_C = 40.0


PAIR_B_DEG = 60.0


TANREG = True


TANREG_LEN = 12.0


TANANG = 60.0


SPLIT = False


DOT_SW = 3.5


GEOCHK = False


GEO_DEG = 45.0


ALT_K = 0


ALT_R = 0.2


def _order(ys, xs):
    """一个分支的像素排成一条路径（从一个端点开始走；闭合的从任意点开始）。"""
    pts = list(zip(ys.tolist(), xs.tolist()))
    S = set(pts)
    nb = lambda p: [(p[0] + dy, p[1] + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy or dx) and (p[0] + dy, p[1] + dx) in S]
    start = next((p for p in pts if len(nb(p)) <= 1), pts[0])
    path, seen, cur = [start], {start}, start
    while True:
        nxt = [q for q in nb(cur) if q not in seen]
        if not nxt:
            break
        nxt.sort(key=lambda q: abs(q[0] - cur[0]) + abs(q[1] - cur[1]))     # 先走四邻域
        cur = nxt[0]; seen.add(cur); path.append(cur)
    return np.array([(x, y) for y, x in path], float)


def graph_of(gray, frame_fix=None, dots=None):
    """返回 dict(sw, nodes={id: (x, y)}, branches=[dict(path, a, b)])：a、b 是两端接的结点 id，悬空端为 None；闭合环 a=b='loop'。"""
    m = WP.cell_mask(gray, frame_fix=frame_fix)
    sk = WP.thin(m)
    if not sk.any():
        return dict(sw=1.0, nodes={}, branches=[], mask=m)
    sw = WP.stroke_width(m, sk)
    dt = WP._dt(m)
    if HOLLOW and (dt > max(sw, 2.0)).any():
        # 离白色超过一个线宽的墨迹只会出现在实心块里（单条线约 0.5 倍，两线相交处约 0.7 倍），去掉后剩下宽约一个线宽的轮廓，
        # 轮廓的骨架正好落在原来的边上
        core = dt > max(sw, 2.0)
        if (DOTS if dots is None else dots):
            # （试过让小块都不掏空，合成集上 0.752 → 0.736，会把小块涂黑面的边缩没）
            # 完全孤立的小实心块（墨迹连通块最大跨度 ≤ 3.5 线宽、且有实心核）整块去掉：它不是线，细化后会剩一小段被数成直线
            n2, lab2, st2, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
            solid = np.zeros(n2, bool)
            solid[np.unique(lab2[dt > max(sw, 2.0)])] = True
            iso = np.zeros(n2, bool); iso[1:] = (np.maximum(st2[1:, 2], st2[1:, 3]) <= DOT_SW * sw) & solid[1:]
            m = m & ~iso[lab2]
            core = core & m
        m = m & ~core
        sk = WP.thin(m)
        dt = WP._dt(m)
    sk = WP.prune(sk, sw)
    ndeg, segs, nlab, slab = WP.skel_graph(sk, sw)
    rep, deg = WP.merge_bridges(ndeg, segs, dt, sw)
    cen = {}
    for i in range(1, len(rep)):
        r = rep[i]
        cen.setdefault(r, []).append(np.argwhere(nlab == i))
    nodes = {r: tuple(np.concatenate(v).mean(0)[::-1]) for r, v in cen.items()}       # (x, y)
    br, extra = [], []
    for s in segs:
        if len(s['ys']) < 2:
            continue
        P = _order(s['ys'], s['xs'])
        att = [rep[i] for i in s['nodes']]
        a = b = None
        if len(att) == 2:
            # 哪一端接哪个结点：按距离
            n0, n1 = nodes[att[0]], nodes[att[1]]
            if math.dist(P[0], n0) + math.dist(P[-1], n1) <= math.dist(P[0], n1) + math.dist(P[-1], n0):
                a, b = att
            else:
                b, a = att
        elif len(att) == 1:
            if math.dist(P[0], nodes[att[0]]) <= math.dist(P[-1], nodes[att[0]]):
                a = att[0]
            else:
                b = att[0]
        elif s['ends'] == 0:
            a = b = 'loop'
        # 结点之间被合并掉的"桥"不当分支
        if a is not None and a == b and a != 'loop' and len(P) < 8 * sw:
            # 挂在线上的小圆圈（Ω 形）周长也可能不到 8 个线宽，按围出的面积和桥区分；放到最后，不打乱已有候选点的编号
            if SMALLLOOP and abs(float(np.dot(P[:, 0], np.roll(P[:, 1], 1)) - np.dot(P[:, 1], np.roll(P[:, 0], 1)))) / 2 >= SMALLLOOP_AREA * sw * sw:
                extra.append(dict(path=P, a=a, b=b))
            continue
        br.append(dict(path=P, a=a, b=b))
    br += extra
    G = dict(sw=sw, nodes=nodes, branches=br, mask=m, merged={r for r in set(rep[1:]) if sum(1 for x in rep[1:] if x == r) > 1})
    _rotate_loops(G)
    return G


def _turn(path, i, r, closed):
    """路径第 i 点处、两侧各走到距离 r 的点的转角（度）。闭合路径首尾相接。"""
    n = len(path)

    def far(step):
        j = i
        for _ in range(n):
            k = j + step
            if closed:
                k %= n
            elif not 0 <= k < n:
                break
            j = k
            if math.dist(path[j], path[i]) >= r:
                break
        return path[j]
    v1, v2 = far(-1) - path[i], far(1) - path[i]
    n1, n2 = np.hypot(*v1), np.hypot(*v2)
    if n1 < 0.6 * r or n2 < 0.6 * r:
        return None
    return 180 - math.degrees(math.acos(np.clip(v1 @ v2 / (n1 * n2), -1, 1)))


def vertices(path, sw, closed=False):
    """折线化后的顶点（路径下标、坐标、转角）。转角在 2 和 4 个线宽两个尺度上量：
    真拐角两个尺度差不多（比值接近 1）；曲线上转角随尺度成比例增大（比值约 0.5）。"""
    if len(path) < 5:
        return []
    ap = cv2.approxPolyDP(path.astype(np.float32).reshape(-1, 1, 2), max(2.0, 0.8 * sw), closed)[:, 0, :]
    idx = sorted({int(np.argmin(np.hypot(*(path - v).T))) for v in ap})
    out = []
    for i in idx:
        if not closed and (i < 2 or i > len(path) - 3):
            continue
        t1, t2 = _turn(path, i, 2 * sw, closed), _turn(path, i, 4 * sw, closed)
        if t1 is None or t2 is None:
            continue
        out.append(dict(i=i, p=tuple(path[i]), turn=t2, ratio=t1 / max(t2, 1e-6)))
    return out


def _rotate_loops(G):
    """闭合环从转角最大的顶点处断开，这样首尾两段在拐角处相接（没有拐角的环是圆，从哪断都一样）。"""
    for b in G['branches']:
        if b['a'] == 'loop':
            V = vertices(b['path'], G['sw'], closed=True)
            if V:
                i = max(V, key=lambda v: v['turn'])['i']
                b['path'] = np.concatenate([b['path'][i:], b['path'][:i + 1]])


def _dir_at(path, from_start, sw):
    """分支在一端的走向（离端点 1.5–4 个线宽处的平均方向，指向分支内部）。"""
    P = path if from_start else path[::-1]
    d = np.hypot(*(P - P[0]).T)
    sel = (d >= 1.5 * sw) & (d <= 4 * sw)
    if not sel.any():
        sel = d > 0
    if not sel.any():
        return None
    v = P[sel].mean(0) - P[0]
    n = np.hypot(*v)
    return v / n if n else None


DIRFIT = True


def _dir_seg(seg, from_start, sw):
    """小段在一端的走向。直线段：去掉两端各 min(1.5 线宽, 弦长 30%) 后做主成分拟合，方向指向段内；
    这样不受拐角处骨架被削成斜角的影响。曲线段或点太少时退回 _dir_at。"""
    P = seg['path']
    if not DIRFIT or seg['kind'] != 'S' or len(P) < 5:
        return _dir_at(P, from_start, sw)
    chord = math.dist(P[0], P[-1])
    if chord < 1e-6:
        return _dir_at(P, from_start, sw)
    trim = min(1.5 * sw, 0.3 * chord)
    d0 = np.hypot(*(P - P[0]).T); d1 = np.hypot(*(P - P[-1]).T)
    Q = P[(d0 >= trim) & (d1 >= trim)]
    if len(Q) < 3:
        Q = P
    mu = Q.mean(0); _, _, vt = np.linalg.svd(Q - mu, full_matrices=False)
    v = vt[0]
    far = (P[-1] - P[0]) if from_start else (P[0] - P[-1])
    if float(v @ far) < 0:
        v = -v
    return v / max(np.hypot(*v), 1e-9)


def _curved_dev(path):
    if len(path) < 5:
        return 0.0
    mu = path.mean(0); u, s, vt = np.linalg.svd(path - mu, full_matrices=False)
    return float(np.abs((path - mu) @ vt[1]).max() / max(1.0, np.ptp((path - mu) @ vt[0])))


def candidates(G):
    """结点、折点、各小段中点。每个候选点给一个 id，供导出小图和读判断。"""
    sw = G['sw']
    out = dict(nodes=[], corners=[], pieces=[])
    for nid, (x, y) in G['nodes'].items():
        out['nodes'].append(dict(id=f'n{nid}', node=nid, p=(x, y)))
    for k, b in enumerate(G['branches']):
        loop = b['a'] == 'loop'
        V = [v for v in vertices(b['path'], sw, closed=False) if v['turn'] >= 15]
        if loop:
            V0 = vertices(b['path'][:-1], sw, closed=True)
            v0 = next((v for v in V0 if v['i'] == 0), None)
            if v0 is None and LOOPFIX:
                # 折线化时顶点不一定恰好落在下标 0（落在 1 或末尾），起点拐角就漏了，整个环少一个拐角（方框少一条边）
                t1, t2 = _turn(b['path'][:-1], 0, 2 * sw, True), _turn(b['path'][:-1], 0, 4 * sw, True)
                if t1 is not None and t2 is not None:
                    v0 = dict(i=0, p=tuple(b['path'][0]), turn=t2, ratio=t1 / max(t2, 1e-6))
            if v0 and v0['turn'] >= 15:
                out['corners'].append(dict(id=f'b{k}v0s', br=k, i=0, p=v0['p'], turn=v0['turn'], ratio=v0['ratio'], loopstart=True))
        for j, v in enumerate(V):
            out['corners'].append(dict(id=f'b{k}v{j}', br=k, i=v['i'], p=v['p'], turn=v['turn'], ratio=v['ratio']))
        cuts = sorted({v['i'] for v in V})
        bounds = sorted({0, len(b['path']) - 1, *cuts})
        for j in range(len(bounds) - 1):
            seg = b['path'][bounds[j]:bounds[j + 1] + 1]
            if len(seg) >= 3:
                # 两端各去掉 1.5 个线宽（粗线拐角处骨架是圆的），只用中间部分量弯曲
                d = np.hypot(*(seg - seg[0]).T); d2 = np.hypot(*(seg - seg[-1]).T)
                mid = seg[(d >= 1.5 * sw) & (d2 >= 1.5 * sw)]
                out['pieces'].append(dict(id=f'b{k}s{j}', br=k, lo=bounds[j], hi=bounds[j + 1], p=tuple(seg[len(seg) // 2]),
                                          dev=_curved_dev(mid if len(mid) >= 5 else seg)))
    return out


def judge_classical(G, C):
    """经典判断：结点按度数和直通对；折点按转角；小段按拟合偏差。返回 {id: 字母}（结点 A–F，折点 C/F，小段 A 直 / B 曲）。"""
    J = {'_mode': 'classical'}
    inc = incidences(G)
    merged = G.get('merged', set())
    for n in C['nodes']:
        dirs = [d for d in inc.get(n['node'], [])]
        k = len(dirs)
        pairs = sum(1 for i in range(k) for j in range(i + 1, k) if dirs[i] is not None and dirs[j] is not None
                    and dirs[i] @ dirs[j] < -math.cos(math.radians(PASS_DEG)))
        J[n['id']] = 'E' if k >= 5 else ('D' if n['node'] in merged else 'A' if pairs >= 2 else 'E') if k == 4 else ('B' if pairs >= 1 else 'E') if k == 3 else 'C'
    for c in C['corners']:
        J[c['id']] = 'C' if c['turn'] >= CORNER_TURN and c.get('ratio', 1) >= 0.65 else 'F'
    for s in C['pieces']:
        J[s['id']] = 'B' if s['dev'] > CURVE_DEV else 'A'
    return J


def incidences(G):
    """每个结点上各分支的出发方向。"""
    out = defaultdict(list)
    for b in G['branches']:
        if b['a'] not in (None, 'loop'):
            out[b['a']].append(_dir_at(b['path'], True, G['sw']))
        if b['b'] not in (None, 'loop'):
            out[b['b']].append(_dir_at(b['path'], False, G['sw']))
    return out


def _cocirc_res(P1, P2, node, sw, node2=None):
    """两段曲线（去掉靠近结点 1.5 个线宽的部分）合起来拟合一个圆：残差 ≤ COC_TOL 个线宽时返回残差（相对线宽），否则 None。"""
    pts = []
    for P, nd in ((P1, node), (P2, node if node2 is None else node2)):
        P = np.asarray(P, float)
        d = np.hypot(*(P - np.asarray(nd, float)).T)
        P = P[d >= 1.5 * sw]
        if len(P) < max(COC_MINLEN * sw, 5):          # 太短的弧拟合不出可靠的圆，交给按方向接
            return None
        pts.append(P[::max(1, len(P) // 40)])
    def fit(X):
        A = np.c_[2 * X[:, 0], 2 * X[:, 1], np.ones(len(X))]
        c, *_ = np.linalg.lstsq(A, (X ** 2).sum(1), rcond=None)
        r2 = c[2] + c[0] ** 2 + c[1] ** 2
        if r2 <= 0:
            return None
        r = math.sqrt(r2)
        return c[:2], r, float(np.sqrt(np.mean((np.hypot(X[:, 0] - c[0], X[:, 1] - c[1]) - r) ** 2)))
    X = np.concatenate(pts)
    u = fit(X)
    if u is None or u[1] > 400:        # 半径比整格还大，近乎直线，不算同一个圆
        return None
    res = u[2] / sw
    if res > COC_TOL:
        return None
    if COC_EACH:
        # 两段各自拟合的圆也要接近：两段短弧合起来总能凑出一个残差不大的圆（内切小圆和大圆在切点处就是这样）
        f1, f2 = fit(pts[0]), fit(pts[1])
        if f1 is None or f2 is None:
            return None
        if min(f1[1], f2[1]) / max(f1[1], f2[1]) < 0.6 or math.dist(f1[0], f2[0]) > 0.35 * max(f1[1], f2[1]):
            return None
    return res


def count_attrs(G, C, J):
    sw = G['sw']
    # 1) 每个分支按判为拐角的折点切成小段；小段的直/曲取所含候选小段的多数（并列算曲）
    pieces_by_br = defaultdict(list)
    for s in C['pieces']:
        pieces_by_br[s['br']].append(s)
    corners_by_br = defaultdict(list)
    for c in C['corners']:
        v = J.get(c['id'])
        if GEOCHK and v in ('A', 'B', 'D', 'E'):                 # 折点只连两条线，这些字母没有意义：按转角改判
            v = 'C' if c['turn'] >= CORNER_TURN else 'F'
        if v == 'C' or (CMAP == 'notF' and v not in (None, 'F')):
            corners_by_br[c['br']].append(c)
    segs = []          # dict(br, lo, hi, kind 'S'/'C', ends=[端点描述, 端点描述])
    for k, b in enumerate(G['branches']):
        cuts = sorted({c['i'] for c in corners_by_br[k]} - {0})
        bounds = [0] + cuts + [len(b['path']) - 1]
        loop = b['a'] == 'loop'
        loop_corner = loop and any(c.get('loopstart') for c in corners_by_br[k])
        parts = []
        for j in range(len(bounds) - 1):
            lo, hi = bounds[j], bounds[j + 1]
            votes = [J.get(s['id'], 'A') for s in pieces_by_br[k] if lo <= (s['lo'] + s['hi']) / 2 <= hi]
            seg = b['path'][lo:hi + 1]
            d0 = np.hypot(*(seg - seg[0]).T); d1 = np.hypot(*(seg - seg[-1]).T)
            mid = seg[(d0 >= 1.5 * sw) & (d1 >= 1.5 * sw)]
            whole = _curved_dev(mid if len(mid) >= 5 else seg)          # 整段（两个拐角之间）的弯曲程度：大半径的缓弧在短小段上看不出来
            if J.get('_mode') == 'classical':
                kind = 'C' if whole > CURVE_DEV else 'S'
                kind = J.get('_kind', {}).get((k, lo, hi), kind)     # 经典置信度对照用（scripts/diag/classic_conf.py）：翻转一整段的曲直，默认没有这个键
            else:
                kind = 'C' if votes and sum(v == 'B' for v in votes) * 2 >= len(votes) else 'S'
            ls = ('corner', (k, 0)) if loop_corner else ('loopstart', k)        # 闭合环的起点：是拐角就当拐角，否则是同一条线的接头
            e0 = ('node', b['a']) if j == 0 and b['a'] not in (None, 'loop') else ('corner', (k, lo)) if j > 0 else ('free', None) if b['a'] is None else ls
            e1 = ('node', b['b']) if j == len(bounds) - 2 and b['b'] not in (None, 'loop') else ('corner', (k, hi)) if j < len(bounds) - 2 else ('free', None) if b['b'] is None else ls
            runs = []
            if SPLIT and J.get('_mode') != 'classical':
                for s in sorted((s for s in pieces_by_br[k] if lo <= (s['lo'] + s['hi']) / 2 <= hi), key=lambda s: s['lo']):
                    v = 'C' if J.get(s['id'], 'A') == 'B' else 'S'
                    if runs and runs[-1][0] == v:
                        runs[-1][2] = s['hi']
                    else:
                        runs.append([v, s['lo'], s['hi']])
            if len(runs) > 1:
                # 直线和弧光滑相接：按连续同类的小段切开，内部切点记 smooth（不算交点、不参与接线）
                bb = [lo] + [r[1] for r in runs[1:]] + [hi]
                for q, r in enumerate(runs):
                    ee0 = e0 if q == 0 else ('smooth', None)
                    ee1 = e1 if q == len(runs) - 1 else ('smooth', None)
                    parts.append(dict(br=k, lo=bb[q], hi=bb[q + 1], kind=r[0], ends=[ee0, ee1], loop=loop, path=b['path'][bb[q]:bb[q + 1] + 1]))
            else:
                parts.append(dict(br=k, lo=lo, hi=hi, kind=kind, ends=[e0, e1], loop=loop, path=b['path'][lo:hi + 1]))
        if loop and len(parts) > 1:          # 闭合环：首尾两段在起点处相接，是同一个接头
            if not corners_by_br[k] or True:
                pass
        segs += parts
    # 2) 并查集：直通的同类小段接成一条线
    par = list(range(len(segs)))

    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    at_node = defaultdict(list)       # 结点 id → [(小段号, 出发方向)]
    for i, s in enumerate(segs):
        P = s['path']
        for end, (t, v) in enumerate(s['ends']):
            if t == 'node':
                d = _dir_seg(s, end == 0, sw)
                at_node[v].append((i, d))
    tan_regions, skip_nodes = [], set()
    geo_bent = set()
    trace = dict(pairs=[]) if J.get('_trace') else None        # 多假设结构：记下每个结点上接线判定离门槛多远、找到哪些相切区域
    if TANREG:
        # 粗线相切：两条线在切点附近贴成一段，骨架在这段两头各长一个三度结点（模型看着都像 T 形）。
        # 两头另外两条分支能两两接上（直线共线、圆弧同圆，且至少一对是曲线）时，整段算一次相切
        for e, s in enumerate(segs):
            (t0, u), (t1, v) = s['ends']
            if t0 != 'node' or t1 != 'node' or u == v or u in skip_nodes or v in skip_nodes:
                continue
            if (u, v) in J.get('_tanoff', ()) or (v, u) in J.get('_tanoff', ()):      # 多假设结构（code/mhs.py）：这一处不按相切区域解释
                continue
            if len(s['path']) > TANREG_LEN * sw or len(at_node[u]) != 3 or len(at_node[v]) != 3:
                continue
            ou = [(i, d) for i, d in at_node[u] if i != e]
            ov = [(i, d) for i, d in at_node[v] if i != e]
            if len(ou) != 2 or len(ov) != 2:
                continue
            for a1, a2 in ((0, 1), (1, 0)):
                pairs = [(ou[0], ov[a1]), (ou[1], ov[a2])]
                ok, kinds = True, []
                for (i, di), (j, dj) in pairs:
                    ki = segs[i]['kind']
                    if ki != segs[j]['kind'] or (i == j and ki != 'C'):
                        ok = False; break
                    if i == j:                                         # 圆的其余部分是同一条分支，两头都接在这对结点上
                        pass
                    elif ki == 'C':
                        if _cocirc_res(segs[i]['path'], segs[j]['path'], G['nodes'][u], sw, G['nodes'][v]) is None:
                            ok = False; break
                    elif di is None or dj is None or float(di @ dj) > -math.cos(math.radians(20)):
                        ok = False; break
                    kinds.append(ki)
                if ok and 'C' in kinds:
                    # 相切时曲线是贴着公用线慢慢分开的：两头曲线离开结点的方向和公用线的延长方向夹角都小。
                    # 小圆跨在线上（相交两次）、半圆端点接在线上（两个 T 形）时，曲线离开得很陡，不收
                    tu = _dir_seg(segs[e], True, sw); tv = _dir_seg(segs[e], False, sw)
                    for (i, di), (j, dj) in pairs:
                        if segs[i]['kind'] != 'C':
                            continue
                        for d, t in ((di, tu), (dj, tv)):
                            if d is None or t is None or float(d @ (-t)) < math.cos(math.radians(TANANG)):
                                ok = False
                if ok and 'C' in kinds:
                    tan_regions.append((u, v, e, pairs, kinds)); skip_nodes |= {u, v}
                    break
        for u, v, e, pairs, kinds in tan_regions:
            for (i, _), (j, _) in pairs:
                par[f(i)] = f(j)
            q = kinds.index('S') if 'S' in kinds else 0              # 公用的一小段归到直线那一对（没有直线时归到第一条曲线）
            segs[e]['kind'] = kinds[q]
            par[f(e)] = f(pairs[q][0][0])
    PP = J.get('_pairp')              # 分支接续判断（code/rel_probe.py）：{(结点, (分支, 端), (分支, 端)): 同一条线的概率}
    PF = J.get('_pairflip', set())    # 多假设：这些分支对的接 / 不接翻过来
    for nid, lst in at_node.items():
        if nid in skip_nodes:
            continue
        if PP is not None and len(lst) >= 3:
            ends = [(i, (segs[i]['br'], 0 if segs[i]['ends'][0] == ('node', nid) else 1)) for i, _ in lst]
            scored = []
            for x in range(len(ends)):
                for y in range(x + 1, len(ends)):
                    (i, a), (j, b) = ends[x], ends[y]
                    p = PP.get((nid, a, b), PP.get((nid, b, a)))
                    if p is None or i == j:
                        continue
                    key = (nid, min(a, b), max(a, b))
                    join = (p > 0.5) != (key in PF)
                    if trace is not None:
                        trace.setdefault('pairs_p', []).append((key, p))
                    if join and segs[i]['kind'] == segs[j]['kind']:
                        scored.append((-p if key not in PF else -(1 - p), i, j))
            if any(PP.get((nid, a, b)) is not None or PP.get((nid, b, a)) is not None for _, a in ends for _, b in ends):
                used = set()
                for _, i, j in sorted(scored):
                    if i in used or j in used:
                        continue
                    par[f(i)] = f(j); used |= {i, j}
                continue
        if J.get(f'n{nid}') in ('F',) and (len(lst) <= 2 or not FFIX):      # 判为没有相接的结点：两段直接接上
            if GEOCHK and len(lst) == 2 and lst[0][1] is not None and lst[1][1] is not None \
                    and float(lst[0][1] @ lst[1][1]) > -math.cos(math.radians(GEO_DEG)):
                geo_bent.add(nid)                                    # 两段方向差得明显，不可能是同一条线经过：不接，算一个交点
                continue
            if len(lst) == 2 and segs[lst[0][0]]['kind'] == segs[lst[1][0]]['kind']:
                par[f(lst[0][0])] = f(lst[1][0])
            continue
        # FFIX：判为 F 却有 3 条以上分支，判断自相矛盾，按方向正常接线
        if J.get(f'n{nid}') == 'C':
            continue
        lab = J.get(f'n{nid}')
        if 'A' in PAIRMODE and lab in ('A', 'D') and len(lst) == 4 and all(d is not None for _, d in lst):
            # 判为交叉或相切的四岔结点：两条线从这里穿过，4 条分支一定两两配对。从 3 种配法里挑最顺的
            def score(pr):
                tot = 0.0
                for (i, di), (j, dj) in pr:
                    tot += float(di @ dj)
                    if segs[i]['kind'] != segs[j]['kind']:
                        tot += 2.0
                    elif segs[i]['kind'] == 'C' and _cocirc_res(segs[i]['path'], segs[j]['path'], G['nodes'][nid], sw) is not None:
                        tot -= 0.5
                return tot
            a0, a1, a2, a3 = lst
            best = min([((a0, a1), (a2, a3)), ((a0, a2), (a1, a3)), ((a0, a3), (a1, a2))], key=score)
            for (i, _), (j, _) in best:
                if segs[i]['kind'] == segs[j]['kind'] and i != j:
                    par[f(i)] = f(j)
            continue
        if 'B' in PAIRMODE and lab == 'B' and len(lst) == 3 and all(d is not None for _, d in lst):
            # T 形：一条线穿过、一条线到此为止。挑最顺的一对同类分支接上
            cand3 = [(float(a[1] @ b[1]), a[0], b[0]) for x, a in enumerate(lst) for b in lst[x + 1:]
                     if segs[a[0]]['kind'] == segs[b[0]]['kind'] and a[0] != b[0]]
            if cand3:
                dot, i, j = min(cand3)
                if dot < -math.cos(math.radians(PAIR_B_DEG)):
                    par[f(i)] = f(j)
            continue
        used = set()
        cand = sorted(((float(a[1] @ b[1]), a[0], b[0]) for x, a in enumerate(lst) for b in lst[x + 1:]
                       if a[1] is not None and b[1] is not None), key=lambda t: t[0])
        if COCIRC:
            # 两段曲线落在同一个圆上就先接上（圆被交点、切点切开后，弦方向在小圆上偏得多，按方向接不上）
            cc = sorted((r, i, j) for x, (i, _) in enumerate(lst) for j, _ in lst[x + 1:]
                        if segs[i]['kind'] == 'C' == segs[j]['kind'] and i != j
                        for r in [_cocirc_res(segs[i]['path'], segs[j]['path'], G['nodes'][nid], sw)] if r is not None)
            for r, i, j in cc:
                if i not in used and j not in used:
                    par[f(i)] = f(j); used |= {i, j}
        for dot, i, j in cand:
            lim = PASS_DEG_C if segs[i]['kind'] == 'C' == segs[j]['kind'] else PASS_DEG      # 曲线的出发方向用弦量，偏差大，门槛放宽
            lim += J.get('_lim', {}).get(nid, 0.0)                                            # 多假设结构：这个结点的接线门槛放宽或收紧
            if trace is not None and i not in used and j not in used and segs[i]['kind'] == segs[j]['kind']:
                trace['pairs'].append((nid, math.degrees(math.acos(max(-1.0, min(1.0, -dot)))) - lim, segs[i]['kind']))
            if dot > -math.cos(math.radians(lim)) or i in used or j in used or segs[i]['kind'] != segs[j]['kind']:
                continue
            par[f(i)] = f(j); used |= {i, j}
    # 闭合环的首尾小段（起点不是拐角时）是同一条
    by_loop = defaultdict(list)
    for i, s in enumerate(segs):
        if s['loop']:
            by_loop[s['br']].append(i)
    for k, idx in by_loop.items():
        if len(idx) >= 1 and segs[idx[0]]['kind'] == segs[idx[-1]]['kind'] and not any(c.get('loopstart') for c in corners_by_br[k]):
            par[f(idx[0])] = f(idx[-1])
    if CHAINCURVE:
        # 由几段直线接成的链，合起来明显不共线（大圆弧被切成几小段、每段局部都像直线），整条改判为曲线
        groups = defaultdict(list)
        for i, s in enumerate(segs):
            if s['kind'] == 'S':
                groups[f(i)].append(i)
        for r, idx in groups.items():
            if len(idx) < 2:
                continue
            X = np.concatenate([np.asarray(segs[i]['path'], float) for i in idx])
            mu = X.mean(0); _, _, vt = np.linalg.svd(X - mu, full_matrices=False)
            span = np.ptp((X - mu) @ vt[0])
            if span > 0 and np.abs((X - mu) @ vt[1]).max() / span > CHAINCURVE_DEV:
                for i in idx:
                    segs[i]['kind'] = 'C'
    chains = defaultdict(set)
    for i, s in enumerate(segs):
        chains[s['kind']].add(f(i))
    lines, curves = len(chains['S']), len(chains['C'])
    # 3) 交点、曲直交点、切点、直角
    junction_dirs = []        # 每个交点：[(类, 方向)]
    for u, v, e, pairs, kinds in tan_regions:                         # 一次相切算一个交点
        junction_dirs.append((f't{u}_{v}', [(segs[i]['kind'], di) for (i, di), _ in pairs]))
    for nid, lst in at_node.items():
        if nid in skip_nodes:
            continue
        if J.get(f'n{nid}') == 'F' and nid not in geo_bent:
            continue
        junction_dirs.append((nid, [(segs[i]['kind'], d) for i, d in lst]))
    corner_pts = defaultdict(list)
    for i, s in enumerate(segs):
        for end, (t, v) in enumerate(s['ends']):
            if t == 'corner':
                corner_pts[v].append((s['kind'], _dir_seg(s, end == 0, sw)))
    crossings = len(junction_dirs) + len(corner_pts)
    cl = 0; right = 0
    for _, lst in list(junction_dirs) + list(corner_pts.items()):
        kinds = {k for k, _ in lst}
        if kinds == {'S', 'C'}:
            cl += 1
        st = sorted(math.atan2(d[1], d[0]) for k, d in lst if k == 'S' and d is not None)
        if len(st) >= 2:
            gaps = [(st[(q + 1) % len(st)] - st[q]) % (2 * math.pi) for q in range(len(st))]
            right += sum(1 for g in gaps if abs(math.degrees(g) - 90) <= RTOL)
    tangents = sum(1 for n in C['nodes'] if J.get(n['id']) == 'D' and n['node'] not in skip_nodes) + len(tan_regions)
    curvy = 'C' if lines == 0 and curves else 'S' if curves == 0 else 'M'
    out = dict(lines=lines, curves=curves, crossings_gk=crossings, cl_cross=cl, tangents=tangents, right=right, curvy=curvy)
    if trace is not None:
        trace['tan'] = [(u, v) for u, v, *_ in tan_regions]
        # 每个结点上最后接成同一条线的分支对（分支号, 端），供分支接续判断对照（code/rel_probe.py geo）
        jp = set()
        for nid, lst in at_node.items():
            for x in range(len(lst)):
                for y in range(x + 1, len(lst)):
                    i, j = lst[x][0], lst[y][0]
                    if f(i) == f(j):
                        ei = 0 if segs[i]['ends'][0] == ('node', nid) else 1
                        ej = 0 if segs[j]['ends'][0] == ('node', nid) else 1
                        jp.add((nid, (segs[i]['br'], ei), (segs[j]['br'], ej)))
        trace['joined'] = jp
        out['_trace'] = trace
    # 每个小段的路径、直曲、归属的线，供外框内属性使用
    if True:
        out['_segs'] = [(s['path'], s['kind'], f(i)) for i, s in enumerate(segs)]
        out['_junc'] = [(nid, J.get(f'n{nid}'), len(lst), sorted({k for k, _ in lst})) for nid, lst in junction_dirs]
        out['_corners'] = [(v, sorted({k for k, _ in lst})) for v, lst in corner_pts.items()]
    return out


def _alt_dist(G, C, J, judged, lps, key):
    """计数敏感的属性候选（见 ALT_K）。返回 ({属性: {值: 概率}}, 实际换过的判断个数)。"""
    corner_ids = {c['id'] for c in C['corners']}
    alts = []
    for cid, oid in judged.items():
        p = lps.get(f'{key}|{oid}')
        t1 = J.get(cid)
        if not p or t1 is None:
            continue
        if cid in corner_ids:              # 折点只有"算拐角 / 不算"两种效果
            pc = p.get('C', 0.0)
            p1, (t2, p2) = (pc, ('F', 1 - pc)) if t1 == 'C' else (1 - pc, ('C', pc))
        else:
            p1 = p.get(t1, 0.0)
            rest = [(v, k) for k, v in p.items() if k != t1]
            if not rest:
                continue
            p2, t2 = max(rest)
        r = p2 / max(p1, 1e-9)
        if r >= ALT_R:
            alts.append((min(r, 1.0), cid, t2))
    alts.sort(key=lambda x: -x[0])
    base = count_attrs(G, C, J)
    dist = {a: defaultdict(float) for a in STRUCT}
    for a in STRUCT:
        dist[a][base[a]] += 1.0
    for r, cid, t2 in alts[:ALT_K]:
        J2 = dict(J); J2[cid] = t2
        o2 = count_attrs(G, C, J2)
        for a in STRUCT:
            dist[a][o2[a]] += r
    for a in STRUCT:
        z = sum(dist[a].values())
        dist[a] = {v: w / z for v, w in dist[a].items()}
    return base, dist, len(alts[:ALT_K])


def read_cell(gray, judge='classical', preds=None, key='', lps=None):
    G = graph_of(gray)
    C = candidates(G)
    J = judge_classical(G, C)
    judged = {}
    if judge.split(':')[0] in ('pred', 'hyb', 'mix') and preds is not None:
        # pred：全部用模型；hyb：结点、折点用模型，曲直用经典；mix:<名>:<n/c/s 的组合>：只把指定的几组换成模型（事后分析用）
        kind = judge.split(':')[0]
        grp = {'pred': 'ncs', 'hyb': 'nc'}.get(kind) or judge.split(':')[2]
        J['_mode'] = 'pred' if 's' in grp else 'classical'
        for ids in [C[g] for k, g in (('n', 'nodes'), ('c', 'corners'), ('s', 'pieces')) if k in grp]:
            for c in ids:
                oid = c['id']
                v = preds.get(f'{key}|{oid}') if oid else None
                if v:
                    J[c['id']] = v
                    judged[c['id']] = oid
    if ALT_K and lps is not None:
        base, dist, n = _alt_dist(G, C, J, judged, lps, key)
        base['_dist'] = dist; base['_nalt'] = n
        return base, G, C, J
    return count_attrs(G, C, J), G, C, J
