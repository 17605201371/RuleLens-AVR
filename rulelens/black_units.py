import cv2
import numpy as np


SW_CAP = 20.0


H_FRAC = 0.2


def _dt(m):
    return cv2.distanceTransform(np.pad(m, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]


def _recon(seed, mask):
    """灰度形态学重建（膨胀）：seed ≤ mask。"""
    k = np.ones((3, 3), np.uint8)
    g = np.minimum(seed, mask)
    for _ in range(2000):
        g2 = np.minimum(cv2.dilate(g, k), mask)
        if np.array_equal(g2, g):
            break
        g = g2
    return g


def _peaks(f, h):
    """f 的 h-极大个数（f 在块外为 0）。"""
    hm = _recon(np.maximum(f - h, 0), f)
    rm = (hm - _recon(np.maximum(hm - 0.5, 0), hm)) > 0.25          # hm 的区域极大
    n, _ = cv2.connectedComponents(rm.astype(np.uint8), connectivity=8)
    return n - 1


def blob_units(m, sw, dt=None):
    dt = _dt(m) if dt is None else dt
    sw = min(sw, SW_CAP)
    thr = max(2.5, 0.95 * sw)
    core = (dt >= thr).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
    tot = 0
    for i in range(1, n):
        if st[i, 4] < 4:
            continue
        x, y, w, h = st[i, :4]
        sub = lab[y:y + h, x:x + w] == i
        f = np.where(sub, dt[y:y + h, x:x + w], 0).astype(np.float32)
        f = np.pad(f, 1)
        tot += max(1, _peaks(f, max(1.5, H_FRAC * float(f.max()))))
    return tot


def _holes(m):
    white = np.pad(~m, 1, constant_values=True).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(white, connectivity=4)
    outer = set(lab[0, :].tolist()) | set(lab[-1, :].tolist()) | set(lab[:, 0].tolist()) | set(lab[:, -1].tolist())
    return [(st[k, 0] - 1, st[k, 1] - 1, st[k, 2], st[k, 3], st[k, 4], cen[k][0] - 1, cen[k][1] - 1)
            for k in range(1, n) if k not in outer and st[k, 4] >= 12]


def square_grid(m):
    """方格阵 → 0/1/2 矩阵（0 白、1 实心黑、2 阴影），不是方格阵返回 None。"""
    sq = [hh for hh in _holes(m) if 0.75 <= hh[2] / hh[3] <= 1.33 and hh[4] / (hh[2] * hh[3]) >= 0.85]
    if len(sq) < 3:
        return None
    s = float(np.median([(hh[2] + hh[3]) / 2 for hh in sq]))
    sq = [hh for hh in sq if abs((hh[2] + hh[3]) / 2 - s) <= 0.15 * s]
    if len(sq) < 3 or s < 12:
        return None
    cx = np.array([hh[5] for hh in sq]); cy = np.array([hh[6] for hh in sq])
    # 格距：白格中心两两之差里，接近 s 的整数倍的最小正间距
    d = [abs(a - b) for arr in (cx, cy) for a in arr for b in arr if abs(a - b) > 0.5 * s]
    if not d:
        return None
    p = float(np.median([v for v in d if v < 1.6 * s] or [np.inf]))
    if not (s < p < 1.6 * s):
        return None
    ys, xs = np.nonzero(m)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    lw = p - s
    nc = int(round((x1 - x0 + 1 - lw) / p)); nr = int(round((y1 - y0 + 1 - lw) / p))
    if nc < 2 or nr < 2 or nc * nr < 4 or nc > 12 or nr > 12:
        return None
    if abs((x1 - x0 + 1 - lw) - nc * p) > 0.25 * p or abs((y1 - y0 + 1 - lw) - nr * p) > 0.25 * p:
        return None
    # 白格中心都要落在格点上
    gx = (cx - x0 - lw / 2) / p - 0.5; gy = (cy - y0 - lw / 2) / p - 0.5
    if np.max(np.abs(gx - np.round(gx))) > 0.2 or np.max(np.abs(gy - np.round(gy))) > 0.2:
        return None
    M = np.zeros((nr, nc), int)
    r0 = max(2, int(0.3 * s)); r1 = max(3, int(0.4 * s))
    for i in range(nr):
        for j in range(nc):
            ccx = x0 + lw / 2 + (j + 0.5) * p; ccy = y0 + lw / 2 + (i + 0.5) * p
            win = m[int(ccy) - r0:int(ccy) + r0 + 1, int(ccx) - r0:int(ccx) + r0 + 1]
            f = win.mean()
            if f < 0.15:
                M[i, j] = 0
            elif f > 0.85:
                M[i, j] = 1
            elif 0.2 <= f and _even(m[int(ccy) - r1:int(ccy) + r1 + 1, int(ccx) - r1:int(ccx) + r1 + 1]):
                M[i, j] = 2                      # 阴影（斜线、网点、灰色）：格内 3×3 小块都有墨迹；格内放的小圆圈、小黑点四角是空的
            else:
                return None                      # 格子里放着别的图形（黑点、小圆圈），不是涂色方格阵
    return M


def _even(win):
    """格内墨迹是否铺满：切成 3×3 小块，每块墨迹比例都 ≥ 0.08。"""
    h, w = win.shape
    if h < 6 or w < 6:
        return False
    return all(win[a * h // 3:(a + 1) * h // 3, b * w // 3:(b + 1) * w // 3].mean() >= 0.08 for a in range(3) for b in range(3))


def ball_grid2(m):
    """球阵 → 0/1 矩阵（1 黑球），不是返回 None。和 wq_pixel.ball_grid 相同，只是圆环在一段半径上找最大覆盖。"""
    circ = [(hh[5], hh[6], (hh[2] + hh[3]) / 2) for hh in _holes(m)
            if 0.8 <= hh[2] / hh[3] <= 1.25 and 0.68 <= hh[4] / (hh[2] * hh[3]) <= 0.86]
    if len(circ) < 2:
        return None
    C = np.array(circ)
    d_in = float(np.median(C[:, 2]))
    C = C[np.abs(C[:, 2] - d_in) <= 0.2 * d_in]
    if len(C) < 2 or d_in < 8:
        return None
    nn = [min(np.hypot(*(C[i, :2] - C[j, :2])) for j in range(len(C)) if j != i) for i in range(len(C))]
    pitch = float(np.median(nn))
    if not (d_in < pitch <= 2.2 * d_in):
        return None
    ys, xs = np.nonzero(m)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    D = (x1 - x0 + 1) - pitch * round((x1 - x0 + 1 - d_in) / pitch)     # 外径：外接框减去整数个格距
    nc = int(round((x1 - x0 + 1 - D) / pitch)) + 1
    nr = int(round((y1 - y0 + 1 - D) / pitch)) + 1
    if not (d_in <= D <= 1.6 * d_in) or nc < 2 or nr < 2 or nc * nr < 6 or nc > 10 or nr > 10:
        return None
    px = (x1 - x0 + 1 - D) / (nc - 1); py = (y1 - y0 + 1 - D) / (nr - 1)
    if not (0.88 * pitch <= px <= 1.12 * pitch and 0.88 * pitch <= py <= 1.12 * pitch):
        return None
    H, W = m.shape
    ang = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    md = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8))
    M = np.zeros((nr, nc), int)
    for i in range(nr):
        for j in range(nc):
            cx, cy = x0 + D / 2 + j * px, y0 + D / 2 + i * py
            ring = 0.0
            for rr in np.linspace(d_in / 2, D / 2, 5):
                rx = np.clip(np.round(cx + rr * np.cos(ang)).astype(int), 0, W - 1)
                ry = np.clip(np.round(cy + rr * np.sin(ang)).astype(int), 0, H - 1)
                ring = max(ring, md[ry, rx].mean())
            r0 = max(2, int(0.25 * d_in))
            core = m[max(0, int(cy) - r0):int(cy) + r0 + 1, max(0, int(cx) - r0):int(cx) + r0 + 1].mean()
            if ring < 0.8 or 0.2 < core < 0.7:
                return None
            M[i, j] = int(core >= 0.7)
    return M


def black_units(m, sw, dt=None):
    """返回 (黑色单元数, 来源)：来源 'square' / 'ball' / 'blob'。"""
    if m.sum() < 20:
        return 0, 'blob'
    G = square_grid(m)
    if G is not None:
        return int((G > 0).sum()), 'square'
    B = ball_grid2(m)
    if B is not None:
        return int(B.sum()), 'ball'
    return blob_units(m, sw, dt), 'blob'
