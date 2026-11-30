import re
import numpy as np
from PIL import Image
from .panels import find_cells
from .panels import is_qmark


CIRC = '①②③④⑤⑥⑦⑧⑨'


def load(path, scale_to=None):
    im = Image.open(path).convert('L')
    if scale_to:
        s = scale_to / im.width
        if abs(s - 1) > 0.05:
            im = im.resize((round(im.width * s), round(im.height * s)), Image.BICUBIC)
    return im


def qmark_score(g, r):
    """问号格的可信度：is_qmark 为真时，按“上方弯钩 + 下方小点”的竖直排布打分；否则 0。"""
    if not is_qmark(g, r):
        return 0.0
    import cv2
    x, y, w, h = r
    a = (g[y + 6:y + h - 6, x + 6:x + w - 6] < 128).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(a)
    comps = sorted([(st[k][4], cen[k][1], cen[k][0]) for k in range(1, n) if st[k][4] > 20], reverse=True)
    if len(comps) != 2:
        return 0.0
    (a_big, y_big, x_big), (a_dot, y_dot, x_dot) = comps
    ok = y_dot > y_big and a_dot < 0.5 * a_big and abs(x_dot - x_big) < 0.25 * w
    return 1.0 if ok else 0.3


def split_groups(rw):
    """一行格子按间距分组：间距大于格宽的 0.3 倍视为两组之间的空隙。"""
    w = np.median([c[2] for c in rw])
    groups, cur = [], [rw[0]]
    for a, b in zip(rw, rw[1:]):
        if b[0] - (a[0] + a[2]) > 0.3 * w:
            groups.append(cur); cur = [b]
        else:
            cur.append(b)
    groups.append(cur)
    return groups


def aligned(rows, tol=0.15):
    xs = [[c[0] for c in rw] for rw in rows]
    w = np.median([c[2] for rw in rows for c in rw])
    return all(len(r) == len(xs[0]) for r in xs) and all(abs(a - b) < tol * w for r in xs[1:] for a, b in zip(r, xs[0]))


def parse(im):
    """返回 dict(kind, stem=[dict(box, q, grp, row, col)], options={A..D: box}, items=[box…], qpos=题干中问号格的序号)。"""
    rows, g = find_cells(im)
    rows = [rw for rw in rows if rw]
    out = dict(kind='unknown', stem=[], options={}, items=[], qpos=None, size=im.size)
    if not rows:
        return out
    flat = [c for rw in rows for c in rw]
    # inline：一行 ≥ 8 格，最大间距右侧正好 4 格
    if len(rows) == 1 and len(rows[0]) >= 8:
        rw = rows[0]
        gaps = [b[0] - (a[0] + a[2]) for a, b in zip(rw, rw[1:])]
        k = int(np.argmax(gaps))
        if len(rw) - (k + 1) == 4:          # 最大间距右边正好 4 格：选项
            out.update(kind='inline', options=dict(zip('ABCD', rw[k + 1:])))
            gs = split_groups(rw[:k + 1])
            out['stem'] = [dict(box=c, grp=i, row=0, col=j) for i, grp in enumerate(gs) for j, c in enumerate(grp)]
        else:
            return out
    elif len(rows) >= 2 and len(rows[-1]) == 4:
        stem_rows = rows[:-1]
        out['options'] = dict(zip('ABCD', rows[-1]))
        if len(stem_rows) == 3 and all(len(r) == 3 for r in stem_rows) and aligned(stem_rows):
            out['kind'] = 'grid9'
            out['stem'] = [dict(box=c, grp=0, row=i, col=j) for i, rw in enumerate(stem_rows) for j, c in enumerate(rw)]
        elif len(stem_rows) == 1:
            out['kind'] = 'seq'
            gs = split_groups(stem_rows[0])
            out['stem'] = [dict(box=c, grp=k, row=0, col=j) for k, grp in enumerate(gs) for j, c in enumerate(grp)]
        elif len(stem_rows) == 2:          # 两组上下排放
            out['kind'] = 'seq'
            out['stem'] = [dict(box=c, grp=i, row=i, col=j) for i, rw in enumerate(stem_rows) for j, c in enumerate(rw)]
        else:
            return out
    elif len(flat) in (6, 8) and all(len(rw) in (2, 3, 4, 6, 8) for rw in rows):
        out['kind'] = 'group'
        out['items'] = flat
        return out
    else:
        return out
    # 问号格：只在题干格里找，取最像问号的一个
    sc = [qmark_score(g, s['box']) for s in out['stem']]
    for s in out['stem']:
        s['q'] = False
    if max(sc) > 0:
        k = int(np.argmax(sc)); out['stem'][k]['q'] = True; out['qpos'] = k
    return out


def parse_partitions(text):
    """把分组题选项文字解析成划分：'A、①②⑥，③④⑤\\nB、…' → {'A': ([1,2,6],[3,4,5]), …}。只认圈数字。"""
    parts = {}
    # 一行里可能有几个选项（如 'B、①④⑥，②③⑤ C、①③⑤，②④⑥'），按“字母+分隔符”切开，不按行切
    for m in re.finditer(r'([A-D])\s*[、.．:：]\s*([^A-D]*)', text):
        body = m.group(2)
        if not any(ch in CIRC for ch in body):
            continue
        segs = [seg for seg in re.split(r'[，,;；\s]+', body) if any(ch in CIRC for ch in seg)]
        if len(segs) >= 2:
            parts[m.group(1)] = tuple(sorted(CIRC.index(ch) + 1 for ch in seg if ch in CIRC) for seg in segs[:2])
    return parts
