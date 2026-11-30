import cv2
import numpy as np
from PIL import Image


def find_cells(path):
    """找方框小图。先找矩形“洞”（白色区域），再按行用贯穿整行的竖线补漏（图形碰到方框时洞不是矩形）。
    path 可以是文件路径，也可以是 PIL 图像。"""
    g = np.array((path if isinstance(path, Image.Image) else Image.open(path)).convert('L'))
    dark = (g < 180).astype(np.uint8)
    cs, hier = cv2.findContours(dark, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    cand = []
    for i, c in enumerate(cs):
        if hier[0][i][3] < 0:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if 70 <= w <= 480 and 70 <= h <= 480 and 0.6 <= w / h <= 1.7 and cv2.contourArea(c) / (w * h) >= 0.85:
            cand.append((x, y, w, h))
    cells = [a for a in cand if not any(b != a and b[0] <= a[0] and b[1] <= a[1] and b[0] + b[2] >= a[0] + a[2]
                                         and b[1] + b[3] >= a[1] + a[3] for b in cand)]
    cells.sort(key=lambda r: (r[1] + r[3] / 2, r[0]))
    rows = []
    for r in cells:
        if rows and abs((rows[-1][0][1] + rows[-1][0][3] / 2) - (r[1] + r[3] / 2)) < 40:
            rows[-1].append(r)
        else:
            rows.append([r])
    out = []
    for rw in rows:
        y0 = int(np.median([r[1] for r in rw])); y1 = int(np.median([r[1] + r[3] for r in rw]))
        wmed = np.median([r[2] for r in rw])
        full = np.where((g[y0:y1] < 180).sum(0) >= 0.9 * (y1 - y0))[0]
        xs = [int(a) for k, a in enumerate(full) if k == 0 or a - full[k - 1] > 3]
        add = [(a + 3, y0, b - a - 3, y1 - y0) for a, b in zip(xs, xs[1:])
               if 0.75 * wmed <= b - a <= 1.3 * wmed and not any(abs(r[0] - a) < 0.3 * wmed for r in rw)]
        out.append(sorted(rw + add))
    return out, g


def is_qmark(g, r):
    """问号格：墨迹只有两块（弯钩 + 点），整体窄，笔画粗。"""
    x, y, w, h = r
    a = (g[y + 6:y + h - 6, x + 6:x + w - 6] < 128).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(a)
    big = [s for s in st[1:] if s[4] > 20]
    if len(big) != 2:
        return False
    ys, xs = np.where(a)
    thick = cv2.distanceTransform(a, cv2.DIST_L2, 3).max()
    return bool((xs.max() - xs.min()) < 0.5 * w and thick >= 4)
