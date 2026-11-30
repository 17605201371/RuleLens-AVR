import cv2
import numpy as np


MIN_INK = 8


MIN_HOLE = 12


SPUR = 2.5


TIP_K = 2.5


STROKE_SPUR = 1.5


THR = 150


SIDE = 448


FRAME_FIX = True


def cell_mask(g, box=None, inset=3, thr=THR, side=SIDE, frame_fix=None):
    """g：灰度 numpy 数组（或 PIL 图）；box=(x, y, w, h) 是小图方框内的白区。
    返回墨迹布尔图（长边缩放到 side），已去掉贴边的外框残线。"""
    g = np.asarray(g.convert('L') if hasattr(g, 'convert') else g)
    if box is not None:
        x, y, w, h = [int(v) for v in box]
        g = g[y + inset:y + h - inset, x + inset:x + w - inset]
    if side and max(g.shape) != side:
        s = side / max(g.shape)
        g = cv2.resize(g, (max(1, round(g.shape[1] * s)), max(1, round(g.shape[0] * s))), interpolation=cv2.INTER_CUBIC)
    m = g < thr
    H, W = m.shape
    band = max(3, int(0.04 * min(H, W)))
    band2 = max(band, int(0.10 * min(H, W)))
    if (FRAME_FIX if frame_fix is None else frame_fix):
        # 贴边且几乎占满整行/整列的是外框。每条边从外往里走：4% 以内照旧逐行去；外框在 4% 处还没结束时继续往里去，
        # 直到外框结束（遇到不满的一行）或到 10%。原来只看 4%，外框靠里时会留一圈细线，把线宽估计拉低
        sides = [lambda k: np.s_[k, :], lambda k: np.s_[H - 1 - k, :], lambda k: np.s_[:, k], lambda k: np.s_[:, W - 1 - k]]
        for f in sides:
            prev = False
            for k in range(band2):
                frac = m[f(k)].mean()
                if k >= band:                       # 4% 以外：只在外框连续、且几乎横贯整格（≥92%）时继续；图形自己的外边框通常到不了
                    if not prev or frac < 0.92:
                        break
                full = frac > 0.6
                if full:
                    m[f(k)] = False
                prev = full
    else:
        for k in range(band):                     # 贴边且几乎占满整行/整列的是外框
            for sl in (np.s_[k, :], np.s_[H - 1 - k, :]):
                if m[sl].mean() > 0.6:
                    m[sl] = False
            for sl in (np.s_[:, k], np.s_[:, W - 1 - k]):
                if m[sl].mean() > 0.6:
                    m[sl] = False
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool); keep[1:] = st[1:, 4] >= MIN_INK
    if (FRAME_FIX if frame_fix is None else frame_fix):
        # 外框去掉后剩下的碎块（框角的 L 形小块、切进来的邻格框线头）：整块落在 10% 边带里、且长宽都不到边长 20%
        for i in range(1, n):
            x, y, w, h = st[i, :4]
            bx = x + w <= band2 or x >= W - band2
            by = y + h <= band2 or y >= H - band2
            corner = bx and by                                   # 框角的 L 形小块：横竖都落在边带里
            thin = (bx or by) and min(w, h) <= 3 and max(w, h) < 0.2 * min(H, W)   # 贴边的细线头
            # 孤立的外框边：贴着左右（或上下）边带、细而长的一整块（外框上下两边已去掉、只剩两条竖边时）
            side_v = bx and w <= 0.06 * W and h >= 0.7 * H
            side_h = by and h <= 0.06 * H and w >= 0.7 * W
            if corner or thin or side_v or side_h:
                keep[i] = False
    return keep[lab]


def thin(m):
    """Guo-Hall 细化。"""
    from .thin_gh import thin_gh
    return thin_gh(m)


def _crossing(sk):
    """交叉数：绕 8 邻域一圈从无到有的次数。斜线的阶梯像素邻居数是 3，但交叉数是 2，不能用邻居数判结点。"""
    p = np.pad(sk.astype(np.uint8), 1)
    nb = [p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:], p[2:, 2:], p[2:, 1:-1], p[2:, :-2], p[1:-1, :-2], p[:-2, :-2]]
    return sum(((nb[k] == 0) & (nb[(k + 1) % 8] == 1)).astype(np.int32) for k in range(8))


def stroke_width(m, sk=None):
    sk = thin(m) if sk is None else sk
    if not sk.any():
        return 1.0
    dt = cv2.distanceTransform(np.pad(m, 1).astype(np.uint8), cv2.DIST_L2, 3)[1:-1, 1:-1]
    return float(max(1.0, 2 * np.median(dt[sk])))


def skel_graph(sk, sw):
    """骨架 → 结点和分支。结点：度 ≥3 的骨架像素，相距一个线宽以内的并成一个。
    返回 (结点度数列表, 每个分支 dict(px=像素数, ends=悬空端数, nodes=[相接结点])), 结点标号图)。"""
    J = sk & (_crossing(sk) >= 3)
    r = max(1, int(round(sw)))
    Jd = cv2.dilate(J.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))).astype(bool) & sk
    nn, nlab = cv2.connectedComponents(Jd.astype(np.uint8), connectivity=8)
    rest = sk & ~Jd
    ns, slab = cv2.connectedComponents(rest.astype(np.uint8), connectivity=8)
    ndeg = [0] * nn
    segs = []
    H, W = sk.shape
    rcn = _crossing(rest)
    for s in range(1, ns):
        ys, xs = np.nonzero(slab == s)
        ends = [(y, x) for y, x in zip(ys, xs) if rcn[y, x] <= 1]
        if len(ys) == 1:
            ends = ends * 2
        att, free = [], 0
        for (y, x) in ends:
            nb = nlab[max(0, y - 1):y + 2, max(0, x - 1):x + 2]
            ids = sorted(set(nb[nb > 0].tolist()))
            if ids:
                att.append(ids[0])
            else:
                free += 1
        for i in att:
            ndeg[i] += 1
        segs.append(dict(px=len(ys), ends=free, nodes=att, label=s, ys=ys, xs=xs))
    # 结点之间直接相邻（中间没有分支像素）的情况：两个结点区域相邻时已被并成一个，这里不用处理
    return ndeg, segs, nlab, slab


def _node_center(nlab, i):
    return np.argwhere(nlab == i).mean(0)


def _branch_dir(seg, c, sw):
    """分支离开结点中心 c 的方向：取离 c 1–3 个线宽的分支像素的平均位置。"""
    P = np.stack([seg['ys'], seg['xs']], 1).astype(float)
    d = np.hypot(*(P - c).T)
    sel = (d >= sw) & (d <= 3 * sw)
    if not sel.any():
        sel = d >= 0
    v = P[sel].mean(0) - c
    n = np.hypot(*v)
    return v / n if n > 0 else v


def _is_tip_spur(seg, segs, ndeg, nlab, sw):
    """锐角顶点的假分支：粗线条在锐角处细化，会从两线汇合处向尖端伸出一截（长约 线宽/sin半角），
    看起来像悬空的线头。判据：结点度为 3，另两条分支夹角 < 80°，这截分支朝着两条分支平分线的反方向（±40°）。"""
    i = seg['nodes'][0]
    if ndeg[i] != 3 or seg['px'] >= 8 * sw:
        return False
    others = [s for s in segs if s is not seg and i in s['nodes']]
    if len(others) != 2:
        return False
    c = _node_center(nlab, i)
    a, b = (_branch_dir(s, c, sw) for s in others)
    cosang = float(np.clip(a @ b, -1, 1))
    if cosang < np.cos(np.radians(80)):
        return False
    # 假分支的长度不超过 TIP_K × (线宽/2)/sin(半角) + 1 个线宽；更长的是真线头（如穿过弧线端点的直线）。
    half = 0.5 * np.arccos(cosang)
    if seg['px'] > TIP_K * 0.5 * sw / max(np.sin(half), 0.05) + sw:
        return False
    bis = a + b; bis /= max(np.hypot(*bis), 1e-9)
    return float(_branch_dir(seg, c, sw) @ -bis) > np.cos(np.radians(40))


def prune(sk, sw, rounds=3, spur=None):
    """去毛刺：一端悬空、另一端接结点的分支，长度 < spur×线宽（默认 SPUR），或是锐角顶点的假分支，删掉，重复几轮。"""
    spur = SPUR if spur is None else spur
    sk = sk.copy()
    for _ in range(rounds):
        ndeg, segs, nlab, slab = skel_graph(sk, sw)
        bad = [s['label'] for s in segs if s['ends'] == 1 and len(s['nodes']) == 1 and
               (s['px'] < spur * sw or _is_tip_spur(s, segs, ndeg, nlab, sw))]
        if not bad:
            break
        sk[np.isin(slab, bad)] = False
        sk = thin(sk)
    return sk


BRIDGE = 0.7


NEAR = 1.1


def merge_bridges(ndeg, segs, dt, sw):
    """相切或小角度相交的两条线，墨迹在接触处叠成一段粗带，细化后变成两个 3 度结点夹一小段“桥”。
    真实题目口径这是一个 4 度的交点（切点）。桥：两端接不同结点、长度 < 8×线宽、沿途距离变换中位数 ≥ BRIDGE×线宽；
    或者长度 < NEAR×线宽（几条线几乎交于一点）。
    返回 (合并后每个结点的代表, 合并后的度数)。"""
    par = list(range(len(ndeg)))

    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    deg = list(ndeg)
    for s in segs:
        if s['ends'] == 0 and len(s['nodes']) == 2 and s['nodes'][0] != s['nodes'][1] and s['px'] < 8 * sw:
            if s['px'] < NEAR * sw or np.median(dt[s['ys'], s['xs']]) >= BRIDGE * sw:
                a, b = f(s['nodes'][0]), f(s['nodes'][1])
                if a != b:
                    par[b] = a; deg[a] += deg[b] - 2; deg[b] = 0
    rep = [f(i) for i in range(len(ndeg))]
    return rep, [deg[i] if rep[i] == i else 0 for i in range(len(ndeg))]


def graph_counts(m, dt=None):
    """骨架图上的笔画数、结点数、端点数。"""
    sk = thin(m)
    if not sk.any():
        return dict(strokes=0, junctions=0, endpoints=0, sw=1.0)
    dt = _dt(m) if dt is None else dt
    sw = stroke_width(m, sk)
    sk = prune(sk, sw, spur=STROKE_SPUR)
    ndeg, segs, nlab, slab = skel_graph(sk, sw)
    rep, deg = merge_bridges(ndeg, segs, dt, sw)
    nc, clab = cv2.connectedComponents(sk.astype(np.uint8), connectivity=8)
    odd = np.zeros(nc, int)
    for s in segs:
        if s['ends']:
            odd[clab[s['ys'][0], s['xs'][0]]] += s['ends']
    for i in range(1, len(deg)):
        if rep[i] == i and deg[i] % 2:
            y, x = np.argwhere(nlab == i)[0]
            odd[clab[y, x]] += 1
    strokes = int(sum(max(1, (odd[c] + 1) // 2) for c in range(1, nc)))
    return dict(strokes=strokes, junctions=int(sum(1 for i in range(1, len(deg)) if rep[i] == i and deg[i] >= 3)),
                endpoints=int(sum(s['ends'] for s in segs)), sw=sw)


def holes(m):
    """不碰边框的白色连通区（4 连通）个数。"""
    white = np.pad(~m, 1, constant_values=True).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(white, connectivity=4)
    outer = set(lab[0, :].tolist()) | set(lab[-1, :].tolist()) | set(lab[:, 0].tolist()) | set(lab[:, -1].tolist())
    return int(sum(1 for k in range(1, n) if k not in outer and st[k, 4] >= MIN_HOLE))


CORE = 0.95


def _dt(m):
    return cv2.distanceTransform(np.pad(m, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]


def black_faces(m, sw, dt=None):
    """实心黑块（含黑点）：线条中心离白色约半个线宽，实心块的中心离白色远。数距离变换 ≥ CORE×线宽 的连通核心。
    两线垂直相交处约 0.7 倍线宽；半角为 β 的锐角顶点处墨迹挤厚，最多约 线宽/(1+sinβ)（β=10° 时 0.85 倍），都到不了阈值。
    所以黑点的直径要大于约 2 倍线宽才数得出来（真实题目中的黑点一般 2.5 倍以上）。"""
    dt = _dt(m) if dt is None else dt
    core = (dt >= max(2.5, CORE * sw)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
    return int(sum(1 for i in range(1, n) if st[i, 4] >= 4))


def pixel_attrs(m, with_sym=True):
    """m：墨迹布尔图（cell_mask 的输出）。"""
    out = {}
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    out['parts'] = int(sum(1 for k in range(1, n) if st[k, 4] >= MIN_INK))
    out['regions'] = holes(m)
    dt = _dt(m)
    g = graph_counts(m, dt)
    out.update(strokes=g['strokes'], junctions=g['junctions'], endpoints=g['endpoints'])
    out['black_faces'] = black_faces(m, g['sw'], dt)
    if with_sym:
        if m.sum() < 20:
            out.update(sym_axes=0, sym_type='none', sym_dir='none')
            return out
        out.update(sym_of(m))
        # 黑白分开看：有实心黑块时，黑色区域（实心块）和白色区域（被线条围住的白色面）各自的对称类型
        r = max(1, int(round(0.8 * g['sw'])))
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        blk = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, ker).astype(bool)
        if out['black_faces'] > 0 and blk.sum() >= 20:
            wht = hole_mask(m)
            out['sym_type_black'] = sym_of(blk)['sym_type']
            out['sym_type_white'] = sym_of(wht)['sym_type'] if wht.sum() >= 20 else 'none'
    # 黑白球阵：按矩阵读黑球数、白球数和黑/白球部分的对称（相切的黑球在墨迹里连成一块，黑块数会数少）
    M = ball_grid(m, g['sw'])
    if M is not None:
        out.update(black_faces=int(M.sum()), white_balls=int((M == 0).sum()), grid=M.tolist())
        if with_sym:
            out.update(sym_type_black=grid_sym(M, 1), sym_type_white=grid_sym(M, 0))
    return out


def hole_mask(m):
    """被墨迹围住的白色面（不碰边框、面积 ≥ MIN_HOLE）的并集。"""
    white = np.pad(~m, 1, constant_values=True).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(white, connectivity=4)
    outer = set(lab[0, :].tolist()) | set(lab[-1, :].tolist()) | set(lab[:, 0].tolist()) | set(lab[:, -1].tolist())
    keep = np.zeros(n, bool)
    keep[[k for k in range(1, n) if k not in outer and st[k, 4] >= MIN_HOLE]] = True
    return keep[lab][1:-1, 1:-1]


def ball_grid(m, sw):
    """黑白球矩阵（真实题目中常见：n×m 个等大的圆排成方阵，每个圆或黑或白）。读成 0/1 矩阵（1 = 黑球）；不是这种图返回 None。
    做法：白球的内部是近似圆形的封闭白面，用它们定球径和间距；再在方阵的每个格点上检查有没有圆环、中心是黑是白。
    每个格点都必须有一个球，否则判为不是球阵（防止把普通图形误读成矩阵）。"""
    hm = hole_mask(m)
    n, lab, st, cen = cv2.connectedComponentsWithStats(hm.astype(np.uint8), connectivity=4)
    circ = []
    for k in range(1, n):
        x, y, w, h, A = st[k]
        if 0.8 <= w / h <= 1.25 and 0.68 <= A / (w * h) <= 0.86 and w >= 2 * sw:
            circ.append((cen[k][0], cen[k][1], (w + h) / 2))
    if len(circ) < 2:
        return None
    C = np.array(circ)
    d_in = float(np.median(C[:, 2]))
    # 圆环线宽：从白球中心沿四个方向走出白面后，数连续的墨迹长度（整图的线宽会被黑球拉大，不能用）
    H, W = m.shape
    runs = []
    for cx, cy, d in C:
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            x, y, t = cx, cy, 0
            while 0 <= int(x) < W and 0 <= int(y) < H and not m[int(y), int(x)]:
                x += dx; y += dy
            while 0 <= int(x) < W and 0 <= int(y) < H and m[int(y), int(x)] and t < d:
                x += dx; y += dy; t += 1
            runs.append(t)
    sw = float(np.percentile(runs, 10))               # 相邻的球相切时墨迹会连着走进下一个球，取低分位
    nn = [min(np.hypot(*(C[i, :2] - C[j, :2])) for j in range(len(C)) if j != i) for i in range(len(C))]
    pitch = float(np.median(nn))
    D = min(d_in + 2 * sw, pitch)                      # 球的外径（相切的球阵里等于间距）
    if not (0.9 * D <= pitch <= 2.0 * D):
        return None
    ys, xs = np.nonzero(m)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    nc = int(round((x1 - x0 + 1 - D) / pitch)) + 1
    nr = int(round((y1 - y0 + 1 - D) / pitch)) + 1
    if nc < 2 or nr < 2 or nc * nr < 6 or nc > 10 or nr > 10:
        return None
    px = (x1 - x0 + 1 - D) / (nc - 1); py = (y1 - y0 + 1 - D) / (nr - 1)
    if not (0.85 * pitch <= px <= 1.15 * pitch and 0.85 * pitch <= py <= 1.15 * pitch):
        return None
    H, W = m.shape
    ang = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    M = np.zeros((nr, nc), int)
    for i in range(nr):
        for j in range(nc):
            cx, cy = x0 + D / 2 + j * px, y0 + D / 2 + i * py
            rr = D / 2 - sw / 2
            rx = np.clip(np.round(cx + rr * np.cos(ang)).astype(int), 0, W - 1)
            ry = np.clip(np.round(cy + rr * np.sin(ang)).astype(int), 0, H - 1)
            ring = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8))[ry, rx].mean()
            r0 = max(2, int(0.25 * D))
            core = m[max(0, int(cy) - r0):int(cy) + r0 + 1, max(0, int(cx) - r0):int(cx) + r0 + 1].mean()
            if ring < 0.75 or 0.2 < core < 0.7:
                return None
            M[i, j] = int(core >= 0.7)
    return M


def grid_sym(M, val=1):
    """球阵里取值为 val 的那些球（1 = 黑球、0 = 白球）作为一个图形的对称类型。
    真实题目中“黑球部分 / 白球部分是否对称”看的是这部分自己的形状，所以先裁到它自己的外接框，再查左右、上下翻转
    （外接框是方形时再查两条对角线）和转 180°。"""
    S = (M == val)
    if not S.any():
        return 'none'
    rs, cs_ = np.nonzero(S)
    S = S[rs.min():rs.max() + 1, cs_.min():cs_.max() + 1]
    axes = int((S == S[:, ::-1]).all()) + int((S == S[::-1, :]).all())
    if S.shape[0] == S.shape[1]:
        axes += int((S == S.T).all()) + int((S == S[::-1, ::-1].T).all())
    cs = bool((S == S[::-1, ::-1]).all())
    return 'both' if axes and cs else 'axis' if axes else 'center' if cs else 'none'


DIRS = {0: 'H', 45: 'D1', 90: 'V', 135: 'D2'}


def sym_of(m):
    """对称轴数、对称类型、单轴时的轴方向（sym_dir 类别、sym_angle 角度 0/45/90/135，偏差 > 12° 记为 O）。"""
    from .sym_axes import axes_from_mask, center_from_mask
    r = axes_from_mask(m, n_pts=1500, shift_step=2, return_angles=True)
    k, angs = r if isinstance(r, tuple) else (r, [])
    n = 99 if k is None else int(k)
    cs = center_from_mask(m)
    ax = n > 0
    out = dict(sym_axes=n, sym_type='both' if ax and cs else 'axis' if ax else 'center' if cs else 'none')
    if n == 1:
        a = angs[0] % 180
        near = min(DIRS, key=lambda d: min(abs(a - d), 180 - abs(a - d)))
        if min(abs(a - near), 180 - abs(a - near)) <= 12:
            out.update(sym_dir=DIRS[near], sym_angle=near)
        else:
            out['sym_dir'] = 'O'
    else:
        out['sym_dir'] = 'none' if n == 0 else 'multi'
    return out
