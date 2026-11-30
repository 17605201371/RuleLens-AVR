"""版面与读数：整题图像 → 小图与局部候选 → （近镜判断）→ 逐格属性读数。"""
from collections import defaultdict

import numpy as np
from PIL import Image

from . import derive, pixel as WP, scene3 as S3, scene_graph as SG, scope as SC, skeleton as V, strokes as ST
from .black_units import black_units
from .layout import _one as _parse
from .local_crops import Q_NODE, Q_SEG, _crop, _load448

PIXEL = dict(regions='regions', parts='parts', strokes='strokes', black_faces='black_count', sym_axes='sym_axes', sym_type='sym_type', sym_dir='sym_dir',
             sym_angle='sym_angle', sym_type_black='sym_type_black', sym_type_white='sym_type_white', white_balls='white_count')
PROMPTS = dict(node=Q_NODE, seg=Q_SEG)
WIDTH = 1000


def scaled(image):
    im = Image.open(image).convert('RGB')
    return im.resize((WIDTH, round(im.height * WIDTH / im.width)), Image.Resampling.BICUBIC) if abs(WIDTH / im.width - 1) > .05 else im


def parse_layout(image, question=''):
    """版面解析。返回字典，complete 为 False 表示无法解析；分组题需要 question 里的选项文字。"""
    lay = _parse(('', '', image, question))
    lay['complete'] = bool(lay.pop('版面完整', False))
    return lay


def panels(layout):
    if layout['kind'] == 'group':
        return [(f'g{i + 1}', b) for i, b in enumerate(layout['items'])]
    return [(f's{i}', s['box']) for i, s in enumerate(layout['stem']) if not s['q']] + list(layout['options'].items())


def crop_panel(im, box):
    x, y, w, h = box
    return im.crop((max(0, x - 5), max(0, y - 5), min(im.width, x + w + 5), min(im.height, y + h + 5))).resize((448, 448), Image.Resampling.BICUBIC)


def local_candidates(panel_path, pos):
    """一格的局部候选：结点与折点（node）、线段（seg）。返回 [{id, pos, q, image}]，image 为画了红圈的局部小图。"""
    g = _load448(panel_path)
    G = V.graph_of(np.asarray(g))
    C = V.candidates(G)
    sw, out = G['sw'], []
    for grp, q, W in (('nodes', 'node', max(84, 7 * sw)), ('corners', 'node', max(84, 7 * sw)), ('pieces', 'seg', max(100, 8 * sw))):
        for c in C[grp]:
            out.append(dict(id=f"{pos}|{c['id']}", pos=pos, q=q, image=_crop(g, float(c['p'][0]), float(c['p'][1]), float(W))))
    return out


def collect(candidates, answers):
    """近镜的回答 → (首选, 概率)。answers：[{id, text, lp}]，lp 为首词元的候选概率。"""
    q = {c['id']: c['q'] for c in candidates}
    best, prob = {}, {}
    for r in answers:
        allow = 'ABCDEF' if q[r['id']] == 'node' else 'AB'
        ch = next((x for x in (r['text'] or '').strip().upper() if x in allow), None)
        if ch:
            best[r['id']] = ch
        p = defaultdict(float)
        for t, v in (r.get('lp') or {}).items():
            t = t.strip().upper()
            if len(t) == 1 and t in allow:
                p[t] += v
        if sum(p.values()) > 0:
            prob[r['id']] = {k: v / sum(p.values()) for k, v in p.items()}
    return best, prob


def measure(image, layout, panel_paths, best, prob):
    """逐格读数。panel_paths：{位置: 小图路径}；best、prob 的键为 “位置|候选号”。返回 {位置: {属性: {取值: 概率}}}。"""
    im = np.array(scaled(image).convert('L'))
    cells, masks, details, hard = {}, {}, {}, []
    for pos, box in panels(layout):
        path = panel_paths[pos]
        g = np.asarray(_load448(path))
        m = WP.cell_mask(im, box)
        px = {PIXEL[k]: v for k, v in WP.pixel_attrs(m).items() if k in PIXEL}
        units = black_units(m, WP.stroke_width(m), WP._dt(m))[0] if m.sum() >= 20 else 0
        V.ALT_K = 0
        raw, G, C, J = V.read_cell(g, 'pred:lens', best, key=pos)
        V.ALT_K = 4
        soft = V.read_cell(g, 'pred:lens', best, key=pos, lps=prob)[0]
        V.ALT_K = 0
        cell = {a: {int(v) if a != 'curvy' else v: round(float(p), 4) for v, p in soft['_dist'][a].items()} for a in V.STRUCT}
        cell.update({a: {v: 1.} for a, v in px.items()})
        sc = SG.scene(g, G, C, J)
        sc.update({a: v for a, v in SC.scope_attrs(g, best, pos).items() if not a.startswith('_')})
        sc['black_units'] = units
        cell.update({a: {int(v) if not isinstance(v, str) else v: 1.} for a, v in sc.items()})
        top = lambda a: max(cell[a], key=cell[a].get) if cell.get(a) else None
        b, w, fs = top('black_count'), top('white_count'), top('frame_sides')
        if b is not None and w is not None:
            cell.update(bw_sum={int(b + w): 1.}, bw_diff={int(w - b): 1.}, bw_sign={int(np.sign(w - b)): 1.})
        if b is not None and fs is not None:
            cell['fs_p_blk'] = {int(fs + b): 1.}
        cells[pos], masks[pos] = cell, WP.cell_mask(g)
        try:
            s3 = S3.scene3(g, G, C, J)
        except Exception as e:
            s3 = {'_err': str(e)[:60]}
        if masks[pos].sum() >= 20:
            ends = S3.open_of(masks[pos])
            s3.update(n_ends=ends, open_type='closed' if ends == 0 else 'open')
        details[pos] = s3
        hard.append(ST.one(('', pos, path)))
    derive.derive(cells)
    element = S3.elements(masks)
    for pos, cell in cells.items():
        for a, v in {**details[pos], **element.get(pos, {})}.items():
            cell[a] = {v: 1.}
    for r in hard:
        d = cells[r['pos']].get('strokes') if r else None
        if d and max(d, key=d.get) == r['v0'] and r['k']:
            cells[r['pos']]['strokes'] = {r['硬']: 1.}
    return {pos: {a: {v.item() if isinstance(v, np.generic) else v: float(p) for v, p in d.items()} for a, d in at.items()} for pos, at in cells.items()}
