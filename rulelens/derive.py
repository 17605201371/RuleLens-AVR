from collections import defaultdict


PAIRS = [('lines', 'curves'), ('lines', 'regions'), ('lines', 'cl_cross'), ('curves', 'regions'), ('cl_cross', 'curves'), ('lines', 'parts'), ('regions', 'parts')]


CONST_T = ['const', 'alt', 'grid_const', 'grid_row_const', 'grid_col_const', 'group_const', 'group_binary', 'group_repeat']


def conv(da, db):
    o = defaultdict(float)
    for x, p in da.items():
        for y, q in db.items():
            if isinstance(x, int) and isinstance(y, int) and x < 90 and y < 90:
                o[x - y] += p * q
    o = {k: v for k, v in o.items() if v > 0.01}
    s = sum(o.values())
    return {k: v / s for k, v in o.items()} if s else None


def derive(cells):
    names = []
    for c in cells.values():
        for a, b in PAIRS:
            if a in c and b in c:
                r = conv(c[a], c[b])
                if r:
                    c[f'd_{a}_{b}'] = r
        st = c.get('sym_type')
        if st:
            p = sum(v for k, v in st.items() if k != 'none')
            c['has_sym'] = {'y': p, 'n': 1 - p} if 0 < p < 1 else {'y' if p else 'n': 1.0}
        rg = c.get('regions')
        if rg:
            p = sum(v for k, v in rg.items() if isinstance(k, int) and k > 0)
            c['has_region'] = {'y': p, 'n': 1 - p} if 0 < p < 1 else {'y' if p else 'n': 1.0}
        d = c.get('bw_diff')
        if d:
            c['bw_abs'] = {abs(k): v for k, v in d.items()}
    names = [f'd_{a}_{b}' for a, b in PAIRS]
    return names, ['has_sym', 'has_region'], ['bw_abs']
