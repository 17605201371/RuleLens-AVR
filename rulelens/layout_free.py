import numpy as np


THR = 180


def _runs(mask, min_gap):
    """一维布尔数组里为真的连续段，间隔 < min_gap 的并起来。返回 [(起, 止)]，止不含。"""
    idx = np.where(mask)[0]
    if not len(idx):
        return []
    out, s, p = [], idx[0], idx[0]
    for v in idx[1:]:
        if v - p > min_gap:
            out.append((s, p + 1)); s = v
        p = v
    out.append((s, p + 1))
    return out


def _blobs(ink, y0, y1, min_gap):
    """条带 [y0, y1) 里按竖向空白切出的块：[(x0, x1, ty0, ty1)]（ty 为块内墨迹的上下界）。"""
    band = ink[y0:y1]
    out = []
    for x0, x1 in _runs(band.any(0), min_gap):
        ys = np.where(band[:, x0:x1].any(1))[0]
        out.append((x0, x1, y0 + ys[0], y0 + ys[-1] + 1))
    return out


def _is_label_band(blobs, W):
    """标签带：块都很小（字高、字宽 ≤ 6% 图宽）、块数 2–8。"""
    if not 2 <= len(blobs) <= 8:
        return False
    return all(b[3] - b[2] <= 0.06 * W and b[1] - b[0] <= 0.06 * W for b in blobs)


def _split_by_frames(ink, y0, y1, x0, x1):
    """块内贯穿整带的竖线（框线）位置；返回切开后的 [(a, b)]。"""
    h = y1 - y0
    col = ink[y0:y1, x0:x1].sum(0) >= 0.9 * h
    lines = _runs(col, 2)
    if len(lines) < 3:
        return [(x0, x1)]
    cuts = [x0 + (a + b) // 2 for a, b in lines]
    segs = [(a, b) for a, b in zip(cuts, cuts[1:]) if b - a > 0.04 * ink.shape[1]]
    return segs or [(x0, x1)]


def _med_area(cells):
    return float(np.median([w * h for _, _, w, h in cells]))


def _sizes_ok(cells, ratio):
    """格子面积最大和最小之比不超过 ratio（问号格可能偏小，不计最小的一个）。"""
    a = sorted(w * h for _, _, w, h in cells)
    a = a[1:] if len(a) > 3 else a
    return a[-1] <= ratio * a[0]


def _qmark_inner(g, box, ref_w=None):
    """问号格（兜底版）：格子四边各裁掉 10%（去掉框线残留）；最低的一块是点，其余（≤ 2 块，弯钩可能被裁成两段）是弯钩。
    要求：弯钩比宽高、整体窄；点小，在弯钩正下方。"""
    import cv2
    x, y, w, h = box
    m = max(5, int(0.10 * min(w, h)))
    a = (g[y + m:y + h - m, x + m:x + w - m] < 128).astype(np.uint8)
    if a.size == 0:
        return 0.0
    n, lab, st, cen = cv2.connectedComponentsWithStats(a)
    comps = [st[k] for k in range(1, n) if st[k][4] > 20]
    if not 2 <= len(comps) <= 3:
        return 0.0
    dot = max(comps, key=lambda c: c[1])
    hook = [c for c in comps if c is not dot]
    hx0 = min(c[0] for c in hook); hy0 = min(c[1] for c in hook)
    hx1 = max(c[0] + c[2] for c in hook); hy1 = max(c[1] + c[3] for c in hook)
    hw, hh, ha = hx1 - hx0, hy1 - hy0, sum(c[4] for c in hook)
    ok = (dot[4] < 0.5 * ha and hh >= 1.1 * hw and hw < 0.6 * max(w, ref_w or 0) and max(dot[2], dot[3]) <= 0.35 * hh
          and dot[1] >= hy1 - 3 and abs(dot[0] + dot[2] / 2 - (hx0 + hx1) / 2) < 0.25 * w)
    return 1.0 if ok else 0.0


def complete(lay):
    """兜底切分结果能不能用（同 wq_test_layout 的版面完整口径）。"""
    if lay['kind'] == 'group':
        return len(lay['items']) == 6
    return lay['kind'] in ('seq', 'grid9') and len(lay['options']) == 4 and lay['qpos'] is not None


def parse_any(im):
    """先直接按空白切；不行再擦掉长横线、长竖线（整行套一个大框的面板、组间隔线）后切。"""
    lay = parse_free(im)
    if complete(lay):
        return lay
    lay2 = parse_free(im, erase=True)
    return lay2 if complete(lay2) else lay


def _erase_long_lines(ink, W):
    import cv2
    a = ink.astype(np.uint8)
    hl = cv2.morphologyEx(a, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (int(0.2 * W), 1)))
    vl = cv2.morphologyEx(a, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, int(0.12 * W))))
    lines = cv2.dilate(hl | vl, np.ones((3, 3), np.uint8))
    return ink & ~lines.astype(bool)


def parse_free(im, erase=False):
    from .layout_boxes import qmark_score, split_groups
    g = np.asarray(im.convert('L'))
    H, W = g.shape
    ink = g < THR
    if erase:
        ink = _erase_long_lines(ink, W)
    # 去掉贴边的整图外框（有些题整张图套了一个大框）
    m = 3
    ink[:m] = ink[-m:] = False; ink[:, :m] = ink[:, -m:] = False
    out = dict(kind='unknown', stem=[], options={}, items=[], qpos=None, size=im.size, free='erase' if erase else 'plain')
    bands = [(a, b) for a, b in _runs(ink.any(1), max(6, int(0.012 * W))) if b - a >= 6]
    info = []
    for a, b in bands:
        bl = _blobs(ink, a, b, max(8, int(0.015 * W)))
        info.append(dict(y0=a, y1=b, blobs=bl, label=_is_label_band(bl, W)))
    # 图形带切格子：每带得到若干行（方框连成网格时一带里有多行）
    for k, B in enumerate(info):
        if B['label']:
            continue
        rows, brs = [], []
        for x0, x1, ty0, ty1 in B['blobs']:
            hl = _runs(ink[ty0:ty1, x0:x1].sum(1) >= 0.9 * (x1 - x0), 2)
            strips = [(ty0 + (a0 + b0) // 2, ty0 + (a1 + b1) // 2) for (a0, b0), (a1, b1) in zip(hl, hl[1:])] if len(hl) >= 3 else [(ty0, ty1)]
            br = []
            for r, (sy0, sy1) in enumerate(strips):
                segs = _split_by_frames(ink, sy0, sy1, x0, x1)
                while len(rows) <= r:
                    rows.append([])
                rows[r] += [(a, b, sy0, sy1, len(strips) > 1) for a, b in segs]
                br.append([(a, b, sy0, sy1, len(strips) > 1) for a, b in segs])
            brs.append(br)
        # 九宫格和选项左右并排：左块是 3×3 网格，右块（可能被空白切成几块）合起来一行 4 格
        B['side_opts'] = None
        if len(brs) >= 2 and len(brs[0]) == 3 and all(len(r) == 3 for r in brs[0]):
            right = [sg for br in brs[1:] for r in br for sg in r]
            if all(len(br) == 1 for br in brs[1:]) and len(right) == 4:
                rows = brs[0]
                B['side_opts'] = [(int(a), int(sy0), int(b - a), int(sy1 - sy0)) for a, b, sy0, sy1, _ in sorted(right)]
        # 只有一行时，相邻标签带（下方优先）按标签横坐标归并碎块
        lab = next((info[j] for j in (k + 1, k - 1) if 0 <= j < len(info) and info[j]['label']
                    and abs((info[j]['y0'] if j > k else info[j]['y1']) - (B['y1'] if j > k else B['y0'])) < 0.08 * W), None)
        if len(rows) == 1 and lab and len(lab['blobs']) in (4, 6) and len(rows[0]) > len(lab['blobs']):
            cx = [(b[0] + b[1]) / 2 for b in lab['blobs']]
            groups = [[] for _ in cx]
            for sg in rows[0]:
                groups[int(np.argmin([abs((sg[0] + sg[1]) / 2 - v) for v in cx]))].append(sg)
            if all(groups):
                rows = [[(min(t[0] for t in gr), max(t[1] for t in gr), B['y0'], B['y1'], False) for gr in groups]]
        B['rows'] = []
        for rw in rows:
            cells = []
            for a, b, sy0, sy1, framed in sorted(rw):
                if framed:                                           # 网格里的格子：框线之间就是格子
                    cells.append((int(a), int(sy0), int(b - a), int(sy1 - sy0)))
                    continue
                ys = np.where(ink[sy0:sy1, a:b].any(1))[0]
                if not len(ys):
                    continue
                pad = 8                                              # 紧贴墨迹的框外扩一点（问号判定和裁图都要留边）
                x0, y0 = max(0, int(a) - pad), max(0, int(sy0 + ys[0]) - pad)
                x1, y1 = min(W, int(b) + pad), min(H, int(sy0 + ys[-1] + 1) + pad)
                if x1 - x0 - 2 * pad >= 0.03 * W or y1 - y0 - 2 * pad >= 0.03 * W:    # 太小的碎块（标点、页码）不算格子
                    cells.append((x0, y0, x1 - x0, y1 - y0))
            if cells:
                B['rows'].append(cells)
        B['cells'] = [c for rw in B['rows'] for c in rw]
        B['labels_below'] = len(info[k + 1]['blobs']) if k + 1 < len(info) and info[k + 1]['label'] else 0
    figs = [B for B in info if not B['label'] and B['cells']]
    if not figs:
        return out
    # 分组题：共 6 格，且没有"下方 4 个标签"的选项带
    flat = [c for B in figs for c in B['cells']]
    if len(flat) == 6 and not any(len(B['cells']) == 4 and B['labels_below'] == 4 for B in figs):
        if _sizes_ok(flat, 6):
            out.update(kind='group', items=flat)
        return out
    side = [B for B in figs if B.get('side_opts')]
    if len(side) == 1 and len(figs) == 1:                            # 九宫格和选项左右并排
        figs = [dict(rows=side[0]['rows'], cells=side[0]['cells'], labels_below=0),
                dict(rows=[side[0]['side_opts']], cells=side[0]['side_opts'], labels_below=4)]
    # 选项带：一行 4 格、下方有 4 个标签的图形带；否则最后一条一行 4 格的图形带
    one4 = [i for i, B in enumerate(figs) if len(B['rows']) == 1 and len(B['cells']) == 4]
    oi = next((i for i in reversed(one4) if figs[i]['labels_below'] == 4), one4[-1] if one4 and one4[-1] == len(figs) - 1 else None)
    if oi is None or oi == 0:
        return out
    opts = figs[oi]['cells']
    stem_rows = [rw for B in figs[:oi] for rw in B['rows']]
    stem_all = [c for rw in stem_rows for c in rw]
    if not _sizes_ok(opts, 4) or not _sizes_ok(stem_all, 6) or not 0.25 <= _med_area(stem_all) / _med_area(opts) <= 4:
        return out                                                   # 格子大小差得太多：多半不是一格一格的题（整幅图补缺等）
    out['options'] = dict(zip('ABCD', opts))
    if len(stem_rows) == 3 and all(len(r) == 3 for r in stem_rows):
        out['kind'] = 'grid9'
        out['stem'] = [dict(box=c, grp=0, row=i, col=j) for i, rw in enumerate(stem_rows) for j, c in enumerate(rw)]
    elif len(stem_rows) == 1 and len(stem_rows[0]) >= 3:
        out['kind'] = 'seq'
        gs = split_groups(stem_rows[0])
        out['stem'] = [dict(box=c, grp=k, row=0, col=j) for k, grp in enumerate(gs) for j, c in enumerate(grp)]
    elif len(stem_rows) == 2 and all(len(r) >= 2 for r in stem_rows):
        out['kind'] = 'seq'
        out['stem'] = [dict(box=c, grp=i, row=i, col=j) for i, rw in enumerate(stem_rows) for j, c in enumerate(rw)]
    else:
        out['options'] = {}
        return out
    ref_w = float(np.median([s['box'][2] for s in out['stem']]))       # 无框格子贴着图形裁，问号格窄，按题干格的中位宽度比
    sc = [max(qmark_score(g, s['box']) if s['box'][2] > 12 and s['box'][3] > 12 else 0.0, _qmark_inner(g, s['box'], ref_w)) for s in out['stem']]
    for s in out['stem']:
        s['q'] = False
    if max(sc) > 0:
        k = int(np.argmax(sc)); out['stem'][k]['q'] = True; out['qpos'] = k
    return out
