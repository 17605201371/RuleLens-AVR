import json
import math
from collections import defaultdict
from pathlib import Path


NUMERIC = ['regions', 'parts', 'strokes', 'crossings_gk', 'lines', 'curves', 'right', 'sym_axes', 'cl_cross', 'tangents', 'poly_edges', 'black_count', 'elements', 'crossings', 'white_count', 'black_units', 'frame_contacts', 'inner_cross', 'frame_sides', 'inner_lines', 'inner_curves']


CATEG = ['curvy', 'sym_type', 'sym_dir', 'sym_angle', 'sym_type_black', 'sym_type_white']


CYCLIC = {'sym_angle': (180, (45, 90, 135))}


NO_PARITY = {'sym_axes'}


LAMBDA = dict(const=0.0, arith=0.0, alt=0.0, parity=0.0, cyc=0.0, group_repeat=0.0, group_arith=0.0, group_sum=0.0,
              grid_const=0.0, grid_row_const=0.0, grid_col_const=0.0, grid_row_sum=0.0, grid_col_sum=0.0, grid_arith=0.0,
              group_const=0.0, group_binary=0.0, group_parity=0.0)


NUM_ONLY = {'arith', 'parity', 'group_arith', 'group_sum', 'grid_row_sum', 'grid_col_sum', 'grid_arith', 'group_parity'}


RHO0 = 0.1


DELTA = 0.05


ETA = 0.02


PI2 = 0.0


PAIR_K = 20


ATTR_T = {}


ARITH_D = (-4, -3, -2, -1, 1, 2, 3, 4)


V3_LAMBDA = -1.0


BASE_FILE = Path(__file__).resolve().parents[1] / 'data/wq_synth/base_rates.json'


class BaseRate:
    def __init__(self, counts, numeric, alpha=1.0):
        counts = {(int(v) if numeric else v): c for v, c in counts.items()}
        N = sum(counts.values())
        if numeric:
            hi = max([v for v in counts if v < 90] or [0]) + 3
            dom = set(range(hi + 1)) | set(counts)
        else:
            dom = set(counts) | {'S', 'C', 'M'} if 'S' in counts or 'C' in counts or 'M' in counts else set(counts)
        Z = N + alpha * len(dom)
        self.p = {v: (counts.get(v, 0) + alpha) / Z for v in dom}
        self.floor = 0.5 * alpha / Z
        self.numeric = numeric
        self.par = [sum(p for v, p in self.p.items() if isinstance(v, int) and v % 2 == t) for t in (0, 1)]
        self._s3 = None

    def sum3(self, S):
        """三格之和的自然分布 P_S(S)（三个独立的 P0 卷积）：行和模板里“和”的先验。"""
        if self._s3 is None:
            p1 = {v: p for v, p in self.p.items() if isinstance(v, int) and v < 90}
            s = {0: 1.0}
            for _ in range(3):
                nxt = defaultdict(float)
                for a, pa in s.items():
                    for v, pv in p1.items():
                        nxt[a + v] += pa * pv
                s = nxt
            self._s3 = dict(s)
        return max(self._s3.get(S, 0.0), 1e-9)

    def __call__(self, v):
        return self.p.get(v, self.floor)

    def mass(self, pred):
        kind, x = pred
        return self(x) if kind == 'v' else self.par[x]


_BASE = None


def load_base(path=BASE_FILE):
    raw = json.load(open(path))
    return {k: BaseRate({(int(v) if k in NUMERIC else v): c for v, c in d.items()}, k in NUMERIC) for k, d in raw.items()}


class Cell:
    """一格的读数。d：采样分布 {值: 概率}，当作似然 P(读数|真值 v) ∝ d(v)。
    读数以 η 的概率失效（失效时与真值无关）：P(读数|v) ∝ (1−η)·d(v) + η·D，D = Σ_u d(u)·P0(u)。
    r(v) = P(读数|v) / P(读数)（相对零假设的似然比）= (1−η)·d(v)/D + η：读数不符时的惩罚恰好是 η，与取值稀有与否无关。
    m(pred) = Σ_{v∈S} P0(v)·r(v)：真值落在预测集合 S 里的后验。η=0 时退化成逻辑判定（只认完全符合）。"""
    __slots__ = ('d', 'p0', 'D', 'supp', 'eta')

    def __init__(self, d, p0, eta=None):
        self.d, self.p0 = d, p0
        self.eta = ETA if eta is None else eta
        self.D = max(sum(pv * p0(v) for v, pv in d.items()), 1e-12)
        self.supp = [v for v, pv in d.items() if pv > 0]

    def r(self, v):
        return (1 - self.eta) * self.d.get(v, 0.0) / self.D + self.eta

    def m(self, pred):
        kind, x = pred
        if kind == 'v':
            return self.p0(x) * self.r(x)
        s = sum(pv * self.p0(v) for v, pv in self.d.items() if isinstance(v, int) and v % 2 == x)
        return (1 - self.eta) * s / self.D + self.eta * self.p0.par[x]


def _ints(vals):
    return [v for v in vals if isinstance(v, int) and v < 90]


def t_const(cells, q, p0, **_):
    known = [c for c in cells if c is not None]
    for c in set(v for k in known for v in k.supp):
        yield p0(c) * math.prod(k.r(c) for k in known), ('v', c)


def _arith_params(cells, n):
    out = set()
    idx = [i for i, c in enumerate(cells) if c is not None]
    for i in idx:
        for vi in _ints(cells[i].supp):
            for d in ARITH_D:
                a = vi - d * i
                if a >= 0 and a + d * (n - 1) >= 0:
                    out.add((a, d))
    return out


def t_arith(cells, q, p0, **_):
    n = len(cells)
    known = [(k, c) for k, c in enumerate(cells) if c is not None]
    for a, d in _arith_params(cells, n):
        w = p0(a) / len(ARITH_D) * math.prod(c.r(a + d * k) for k, c in known)
        yield w, ('v', a + d * q)


def t_alt(cells, q, p0, **_):
    ev = [c for k, c in enumerate(cells) if c is not None and k % 2 == 0]
    od = [c for k, c in enumerate(cells) if c is not None and k % 2 == 1]
    if not ev or not od:
        return
    for x in set(v for c in ev for v in c.supp):
        for y in set(v for c in od for v in c.supp):
            if x != y:
                w = p0(x) * p0(y) / max(1 - p0(x), 1e-6) * math.prod(c.r(x) for c in ev) * math.prod(c.r(y) for c in od)
                yield w, ('v', x if q % 2 == 0 else y)


def t_cyc(cells, q, p0, attr=None, **_):
    """循环等差：v_k = (a + d·k) mod 周期（如对称轴依次旋转 45°）。参数 a ~ P0，d 在允许步长里均匀（正反两个方向）。"""
    if attr not in CYCLIC:
        return
    per, steps = CYCLIC[attr]
    ds = [s for s in steps] + [per - s for s in steps if per - s not in steps]
    known = [(k, c) for k, c in enumerate(cells) if c is not None]
    starts = {(v - d * k) % per for k, c in known for v in c.supp if isinstance(v, int) for d in ds}
    for a in starts:
        for d in ds:
            w = p0(a) / len(ds) * math.prod(c.r((a + d * k) % per) for k, c in known)
            yield w, ('v', (a + d * q) % per)


def t_parity(cells, q, p0, **_):
    known = [c for c in cells if c is not None]
    for t in (0, 1):
        if p0.par[t] > 0:
            yield 0.5 * math.prod(c.m(('par', t)) / p0.par[t] for c in known), ('par', t)


def _groups_ok(groups):
    return groups is not None and len(groups) == 2 and len(groups[0]) == len(groups[1]) >= 2


def t_group_repeat(cells, q, p0, groups=None, **_):
    """两组对应位置取值相同。每个位置一个参数（该位置的值），按 P0。"""
    if not _groups_ok(groups):
        return
    L, qk = 1.0, None
    for i, j in zip(*groups):
        a, b = cells[i], cells[j]
        if a is not None and b is not None:
            L *= sum(p0(g) * a.r(g) * b.r(g) for g in set(a.supp) | set(b.supp))
        else:
            qk = a if a is not None else b
    if qk is not None:
        for g in qk.supp:
            yield L * p0(g) * qk.r(g), ('v', g)


def _split(groups, q):
    return (groups[0], groups[1]) if q in groups[1] else (groups[1], groups[0])


def t_group_arith(cells, q, p0, groups=None, **_):
    """两组各自等差、公差相同（首项可不同）。参数：两个首项（按 P0）和公差（均匀）。"""
    if not _groups_ok(groups):
        return
    full, part = _split(groups, q)
    m = len(full)
    pos = part.index(q)
    kn = [(n, cells[k]) for n, k in enumerate(part) if cells[k] is not None]
    for d in ARITH_D:
        a1s = {v - d * n for n, k in enumerate(full) for v in _ints(cells[k].supp)}
        Lf = sum(p0(a1) * math.prod(cells[k].r(a1 + d * n) for n, k in enumerate(full))
                 for a1 in a1s if a1 >= 0 and a1 + d * (m - 1) >= 0)
        if Lf <= 0:
            continue
        a2s = {v - d * n for n, c in kn for v in _ints(c.supp)}
        for a2 in a2s:
            if a2 < 0 or a2 + d * (m - 1) < 0:
                continue
            w = Lf * p0(a2) / len(ARITH_D) * math.prod(c.r(a2 + d * n) for n, c in kn)
            yield w, ('v', a2 + d * pos)


def t_group_sum(cells, q, p0, groups=None, **_):
    """两组各 3 格：第 3 格 = 第 1 格 ± 第 2 格。参数：每组前两格的值（按 P0）和运算符（均匀）。"""
    if not _groups_ok(groups) or len(groups[0]) != 3:
        return
    full, part = _split(groups, q)
    c0, c1, c2 = (cells[k] for k in full)
    pos = part.index(q)
    p = [cells[k] for k in part]
    for op in (1, -1):
        Lf = sum(p0(x) * p0(y) * c0.r(x) * c1.r(y) * c2.r(x + op * y)
                 for x in _ints(c0.supp) for y in _ints(c1.supp) if x + op * y >= 0)
        if Lf <= 0:
            continue
        if pos == 2:
            es = [(x, y, p[0].r(x) * p[1].r(y), x + op * y) for x in _ints(p[0].supp) for y in _ints(p[1].supp)]
        elif pos == 1:
            es = [(x, op * (z - x), p[0].r(x) * p[2].r(z), op * (z - x)) for x in _ints(p[0].supp) for z in _ints(p[2].supp)]
        else:
            es = [(z - op * y, y, p[1].r(y) * p[2].r(z), z - op * y) for y in _ints(p[1].supp) for z in _ints(p[2].supp)]
        for x, y, L, pv in es:
            if x >= 0 and y >= 0 and pv >= 0:
                yield 0.5 * Lf * p0(x) * p0(y) * L, ('v', pv)


ROWS = [[0, 1, 2], [3, 4, 5], [6, 7, 8]]


COLS = [[0, 3, 6], [1, 4, 7], [2, 5, 8]]


def _const_lines(cells, q, p0, lines):
    """每条线内恒定（各线的常数各自按 P0）。"""
    L, qline = 1.0, None
    for ln in lines:
        known = [cells[k] for k in ln if cells[k] is not None]
        if q in ln:
            qline = known
            continue
        L *= sum(p0(c) * math.prod(k.r(c) for k in known) for c in set(v for k in known for v in k.supp))
    for c in set(v for k in qline for v in k.supp):
        yield L * p0(c) * math.prod(k.r(c) for k in qline), ('v', c)


def _sum_lines(cells, q, p0, lines):
    """每条线（3 格）的和都等于 S。生成模型：S ~ P_S（三格之和的自然分布）；
    给定 S，每条线的三个值 ~ P0³ 限制在和为 S 上，即 P0(x)P0(y)P0(z)·[x+y+z=S] / P_S(S)。
    精确读数时题干加答案的似然比是 P_S(S)^−(线数−1)：和越“不自然”，相等越说明问题。"""
    full = [ln for ln in lines if q not in ln]
    part = next(ln for ln in lines if q in ln)
    Ss = set()
    for ln in full:
        a, b, c = (cells[k] for k in ln)
        Ss |= {x + y + z for x in _ints(a.supp) for y in _ints(b.supp) for z in _ints(c.supp)}
    pos = part.index(q)
    kn = [k for k in range(3) if k != pos]
    p = [cells[k] for k in part]
    for S in Ss:
        PS = p0.sum3(S)
        L = PS
        for ln in full:
            a, b, c = (cells[k] for k in ln)
            L *= sum(p0(x) * p0(y) * p0(S - x - y) * a.r(x) * b.r(y) * c.r(S - x - y)
                     for x in _ints(a.supp) for y in _ints(b.supp) if S - x - y >= 0) / PS
            if L <= 0:
                break
        if L <= 0:
            continue
        for u in _ints(p[kn[0]].supp):
            for v in _ints(p[kn[1]].supp):
                z = S - u - v                       # 问号格的值
                if z >= 0:
                    yield L * p0(u) * p0(v) * p0(z) / PS * p[kn[0]].r(u) * p[kn[1]].r(v), ('v', z)


def t_grid_row_const(cells, q, p0, **_):
    yield from _const_lines(cells, q, p0, ROWS)


def t_grid_col_const(cells, q, p0, **_):       # 等价于“各行重复同一序列”
    yield from _const_lines(cells, q, p0, COLS)


def t_grid_row_sum(cells, q, p0, **_):
    yield from _sum_lines(cells, q, p0, ROWS)


def t_grid_col_sum(cells, q, p0, **_):
    yield from _sum_lines(cells, q, p0, COLS)


SEQ_T = dict(const=t_const, arith=t_arith, alt=t_alt, cyc=t_cyc, parity=t_parity, group_repeat=t_group_repeat,
             group_arith=t_group_arith, group_sum=t_group_sum)


GRID_T = dict(grid_const=t_const, grid_row_const=t_grid_row_const, grid_col_const=t_grid_col_const,
              grid_row_sum=t_grid_row_sum, grid_col_sum=t_grid_col_sum, grid_arith=t_arith)


SAME_T = dict(const=t_const, parity=t_parity)


def _add_lines(cells, q, p0, lines):
    """每行三格满足 z = x + y、z = x − y 或 z = y − x（各行同一种）。参数是每行前两格，按 P0；运算符均匀。"""
    full = [ln for ln in lines if q not in ln]
    part = next(ln for ln in lines if q in ln)
    pos = part.index(q)
    ops = ((lambda x, y: x + y), (lambda x, y: x - y), (lambda x, y: y - x))
    for f in ops:
        L = 1.0
        for ln in full:
            a, b, c = (cells[k] for k in ln)
            L *= sum(p0(x) * p0(y) * a.r(x) * b.r(y) * c.r(f(x, y)) for x in _ints(a.supp) for y in _ints(b.supp) if f(x, y) >= 0)
            if L <= 0:
                break
        if L <= 0:
            continue
        p = [cells[k] if k != q else None for k in part]
        if pos == 2:
            for x in _ints(p[0].supp):
                for y in _ints(p[1].supp):
                    z = f(x, y)
                    if z >= 0:
                        yield L * p0(x) * p0(y) * p[0].r(x) * p[1].r(y) / 3, ('v', z)
        else:
            known = p[1 - pos]
            for u in _ints(known.supp):
                for z in _ints(p[2].supp):
                    for v in range(0, 25):
                        x, y = (v, u) if pos == 0 else (u, v)
                        if f(x, y) == z:
                            yield L * p0(u) * p0(v) * known.r(u) * p[2].r(z) / 3, ('v', v)


def _arith_lines(cells, q, p0, lines, shared):
    """每行三格等差。shared：各行公差相同；否则各行公差自己定，问号所在行的公差由已知两格定。"""
    full = [ln for ln in lines if q not in ln]
    part = next(ln for ln in lines if q in ln)
    pos = part.index(q)
    kn = [(n, cells[k]) for n, k in enumerate(part) if k != q]

    def line_l(ln, d):
        a, b, c = (cells[k] for k in ln)
        return sum(p0(x) * a.r(x) * b.r(x + d) * c.r(x + 2 * d) for x in _ints(a.supp) if x + 2 * d >= 0 and x + d >= 0)
    if shared:
        for d in ARITH_D:
            L = math.prod(line_l(ln, d) for ln in full) / len(ARITH_D)
            if L <= 0:
                continue
            for x0 in {v - d * n for n, c in kn for v in _ints(c.supp)}:
                if x0 < 0 or x0 + 2 * d < 0:
                    continue
                yield L * p0(x0) * math.prod(c.r(x0 + d * n) for n, c in kn), ('v', x0 + d * pos)
    else:
        L = math.prod(sum(line_l(ln, d) for d in ARITH_D) / len(ARITH_D) for ln in full)
        if L <= 0:
            return
        for d in ARITH_D:
            for x0 in {v - d * n for n, c in kn for v in _ints(c.supp)}:
                if x0 < 0 or x0 + 2 * d < 0:
                    continue
                yield L * p0(x0) / len(ARITH_D) * math.prod(c.r(x0 + d * n) for n, c in kn), ('v', x0 + d * pos)


def t_grid_row_add(cells, q, p0, **_):
    yield from _add_lines(cells, q, p0, ROWS)


def t_grid_col_add(cells, q, p0, **_):
    yield from _add_lines(cells, q, p0, COLS)


def t_grid_row_arith(cells, q, p0, **_):
    yield from _arith_lines(cells, q, p0, ROWS, True)


def t_grid_col_arith(cells, q, p0, **_):
    yield from _arith_lines(cells, q, p0, COLS, True)


def t_grid_row_arith2(cells, q, p0, **_):
    yield from _arith_lines(cells, q, p0, ROWS, False)


def t_grid_col_arith2(cells, q, p0, **_):
    yield from _arith_lines(cells, q, p0, COLS, False)


def t_group_add(cells, q, p0, groups=None, **_):
    """两组各 3 格，同 _add_lines（比 group_sum 多 z = y − x）。"""
    if not _groups_ok(groups) or len(groups[0]) != 3:
        return
    yield from _add_lines(cells, q, p0, [list(g) for g in groups])


def t_group_arith2(cells, q, p0, groups=None, **_):
    """两组各自等差，公差可以不同。"""
    if not _groups_ok(groups) or len(groups[0]) != 3:
        return
    yield from _arith_lines(cells, q, p0, [list(g) for g in groups], False)


def t_rec(cells, q, p0, **_):
    """递推：后一项等于前两项的和或差的绝对值。"""
    n = len(cells)
    if q != n - 1 or n < 4:
        return
    for f in ((lambda x, y: x + y), (lambda x, y: abs(x - y))):
        # 读数取众数走一遍，这种题数值小，不必对分布积分
        top = [max(c.supp, key=lambda v: c.d[v]) if c is not None and c.supp else None for c in cells]
        if any(not isinstance(v, int) or v >= 90 for v in top[:-1]):
            return
        L = math.prod(cells[k].r(f(top[k - 2], top[k - 1])) for k in range(2, n - 1))
        L *= p0(top[0]) * p0(top[1]) * cells[0].r(top[0]) * cells[1].r(top[1]) / 2
        if L > 0:
            yield L, ('v', f(top[-3], top[-2]))


def enable_v3():
    """启用扩展模板（组内加法与不同公差、递推、行列加减与行列等差）。"""
    new_seq = dict(group_add=t_group_add, group_arith2=t_group_arith2, rec=t_rec)
    new_grid = dict(grid_row_add=t_grid_row_add, grid_col_add=t_grid_col_add, grid_row_arith=t_grid_row_arith, grid_col_arith=t_grid_col_arith,
                    grid_row_arith2=t_grid_row_arith2, grid_col_arith2=t_grid_col_arith2)
    SEQ_T.update(new_seq)
    GRID_T.update(new_grid)
    for k in list(new_seq) + list(new_grid):
        LAMBDA[k] = V3_LAMBDA
        NUM_ONLY.add(k)


def t_group_const2(cells, q, p0, groups=None, **_):
    """两组各自恒定，两组的值不同。默认不启用。"""
    if not _groups_ok(groups):
        return
    full, part = _split(groups, q)
    kf = [cells[k] for k in full]
    kp = [cells[k] for k in part if cells[k] is not None]
    for a in set(v for k in kf for v in k.supp):
        La = p0(a) * math.prod(k.r(a) for k in kf)
        if La <= 0:
            continue
        for b in set(v for k in kp for v in k.supp):
            if b != a:
                yield La * p0(b) / max(1 - p0(a), 1e-6) * math.prod(k.r(b) for k in kp), ('v', b)


def enable_g2():
    SEQ_T['group_const2'] = t_group_const2
    LAMBDA['group_const2'] = 0.0


def enable_v4():
    """再启用无问号序列的续推模板（arith、alt、cyc）与“两组各自恒定”。"""
    enable_g2()
    SAME_T.update(arith=t_arith, alt=t_alt, cyc=t_cyc)


def group_fits(G1, G2, p0, num):
    """一个划分 (G1, G2) 在各模板下相对零假设的似然比（已含参数先验）。"""
    vals = set(v for c in G1 + G2 for v in c.supp)
    out = {}
    out['group_const'] = sum(p0(c1) * p0(c2) / max(1 - p0(c1), 1e-6) *
                             math.prod(c.r(c1) for c in G1) * math.prod(c.r(c2) for c in G2)
                             for c1 in vals for c2 in vals if c1 != c2)
    out['group_binary'] = sum(0.5 * p0(x) * math.prod(c.r(x) for c in A) *
                              math.prod((1 - c.m(('v', x))) / max(1 - p0(x), 1e-6) for c in B)
                              for x in vals for A, B in ((G1, G2), (G2, G1)))
    if num:
        out['group_parity'] = sum(0.5 * math.prod(c.m(('par', t)) / p0.par[t] for c in G1) *
                                  math.prod(c.m(('par', 1 - t)) / p0.par[1 - t] for c in G2)
                                  for t in (0, 1) if p0.par[t] > 0 and p0.par[1 - t] > 0)
    return out


def _eta_of(ea, d):
    """η 可以是常数，也可以是按这一格读数分布给 η 的函数（读数越大越容易错）。"""
    return ea(d) if callable(ea) else ea


def _base(base):
    global _BASE
    if base is None:
        _BASE = _BASE or load_base()
        return _BASE
    return base


def hypotheses(q, dists, base, attrs=None, lam=None, eta=None, aw=None):
    """逐个产生规律实例：(属性, 模板, 先验 π(a)π(T), 题干似然比·参数先验 w, {选项: 符合预测的后验 m_o})。
    分组题的“选项”是划分：m 对拟合的划分为 1，其余为 0，w 是该划分的似然比。
    aw：属性先验的相对权重 {属性: 权重}（缺省 1）；π(a) = (1−ρ0)·aw[a] / Σ aw。不给时各属性均分（原来的做法）。"""
    lam = lam or LAMBDA
    cand = dists.get('stem', []) + dists.get('items', [])
    attrs = attrs or [a for a in NUMERIC + CATEG if a in base and any(a in (d or {}) for d in cand)]
    Zw = sum((aw or {}).get(a, 1.0) for a in attrs) or 1.0
    PA = {a: (1 - RHO0) * (aw or {}).get(a, 1.0) / Zw for a in attrs}
    if q['kind'] == 'group':
        letters = list(q['partitions'])
        for a in attrs:
            pa = PA[a]
            raw = [d.get(a) for d in dists['items']]
            if any(c is None for c in raw):
                continue
            p0 = base[a]; num = a in NUMERIC and a not in NO_PARITY
            ea = eta.get(a) if isinstance(eta, dict) else eta
            cells = [Cell(d, p0, _eta_of(ea, d)) for d in raw]
            Ts = ['group_const', 'group_binary'] + (['group_parity'] if num else [])
            if a in ATTR_T:
                Ts = [T for T in Ts if T in ATTR_T[a]]
            Zl = sum(math.exp(lam[T]) for T in Ts)
            for L, (g1, g2) in q['partitions'].items():
                fits = group_fits([cells[i - 1] for i in g1], [cells[i - 1] for i in g2], p0, num)
                for T, f in fits.items():
                    if f > 0 and T in Ts:
                        yield a, T, pa * math.exp(lam[T]) / Zl, f, {o: float(o == L) for o in letters}, None
        return
    stem = dists['stem']
    qpos = q.get('qpos')
    groups = None
    if q['kind'] in ('seq', 'inline'):
        gs = defaultdict(list)
        for k, s in enumerate(q['stem']):
            gs[s['grp']].append(k)
        groups = [gs[g] for g in sorted(gs)] if len(gs) == 2 else None
    T_set = SAME_T if q['kind'] == 'same' else GRID_T if q['kind'] == 'grid9' else SEQ_T
    for a in attrs:
        pa = PA[a]
        raw = [None if d is None else d.get(a) for d in stem]
        if any(c is None for k, c in enumerate(raw) if k != qpos):
            continue
        p0 = base[a]
        ea = eta.get(a) if isinstance(eta, dict) else eta          # η 可以按属性给（各读数来源标定出的出错率）
        cells = [None if (k == qpos or c is None) else Cell(c, p0, _eta_of(ea, c)) for k, c in enumerate(raw)]
        opts = {o: Cell(d.get(a) or {}, p0, _eta_of(ea, d.get(a) or {})) for o, d in dists['options'].items()}
        qq = len(cells) if q['kind'] == 'same' else qpos
        Ts = [T for T in T_set if not (T in NUM_ONLY and a not in NUMERIC) and not (T == 'parity' and a in NO_PARITY)]
        Ts = [T for T in Ts if T in ('const', 'alt', 'cyc', 'grid_const', 'grid_row_const', 'grid_col_const')] if a in CYCLIC else [T for T in Ts if T != 'cyc']
        if q['kind'] == 'grid9' and len(cells) != 9:
            Ts = [T for T in Ts if T in ('grid_const', 'grid_arith')]
        if a in ATTR_T:
            Ts = [T for T in Ts if T in ATTR_T[a]]
        Zl = sum(math.exp(lam[T]) for T in Ts)
        for T in Ts:
            pT = pa * math.exp(lam[T]) / Zl
            for w, pred in T_set[T](cells, qq, p0, groups=groups, attr=a):
                if w > 0:
                    yield a, T, pT, w, {o: c.m(pred) for o, c in opts.items()}, p0.mass(pred)


def solve(q, dists, attrs=None, base=None, lam=None, top=5, eta=None, pair=None, aw=None, ret_mass=False, **_):
    """q：版面（kind、qpos、stem 的 grp/row/col、partitions）。
    dists：{'stem': [ {属性: {值: 概率}} …（问号格为 None）], 'options': {字母: {属性: …}}, 'items': [ … ]（分组题）}。
    base：{属性: BaseRate}，缺省读 data/wq_synth/base_rates.json。
    返回 dict(scores={选项: 后验}, answer, p_null=零假设的后验, rules=[(属性, 模板, 后验, 最支持的选项)…])。"""
    base = _base(base)
    pair = PI2 if pair is None else pair
    letters = list(q['partitions']) if q['kind'] == 'group' else list(dists['options'])
    mass = defaultdict(lambda: defaultdict(float))       # (属性, 模板) → 选项 → 后验质量
    inst = []                                             # 单规律实例，供双规律组合用
    for a, T, pT, w, mo, PS in hypotheses(q, dists, base, attrs, lam, eta, aw):
        if PS is None:                                    # 分组题：w 就是该划分的似然比
            for o, m in mo.items():
                if m:
                    mass[(a, T)][o] += pT * w
            continue
        Ra = {o: mo[o] / PS for o in letters}
        Rd = {o: (1 - DELTA) * max(1 - mo[o], 0.0) / max(1 - PS, 1e-6) + DELTA for o in letters}
        allD = math.prod(Rd.values())
        sm = {o: (1 - pair) * pT * w * Ra[o] * allD / Rd[o] for o in letters}
        for o in letters:
            mass[(a, T)][o] += sm[o]
        if pair > 0:
            # 按题干证据排（只选中两个选项的规律单独看质量很小，但正是双规律要的）
            inst.append((pT * w, a, T, pT, w, mo, PS))
    if pair > 0 and len(inst) > 1:
        # 双规律：题干同时符合两条规律（不同属性），正确项两条都符合，每个干扰项至少不符合一条。
        # 先验 (1−ρ0)·π2·π(a1,T1)·π(a2,T2)·2；只组合单规律质量最大的 PAIR_K 个实例（其余的贡献可忽略）
        inst.sort(key=lambda t: -t[0])
        top_i = inst[:PAIR_K]
        for x in range(len(top_i)):
            for y in range(x + 1, len(top_i)):
                _, a1, T1, p1, w1, m1, S1 = top_i[x]
                _, a2, T2, p2, w2, m2, S2 = top_i[y]
                if a1 == a2:
                    continue
                prior = 2 * pair * p1 * p2 / (1 - RHO0)
                Ra = {o: (m1[o] / S1) * (m2[o] / S2) for o in letters}
                Rd = {o: (1 - DELTA) * max(1 - m1[o] * m2[o], 0.0) / max(1 - S1 * S2, 1e-6) + DELTA for o in letters}
                allD = math.prod(Rd.values())
                key = tuple(sorted([(a1, T1), (a2, T2)]))
                for o in letters:
                    mass[(key[0][0] + '+' + key[1][0], key[0][1] + '+' + key[1][1])][o] += prior * w1 * w2 * Ra[o] * allD / Rd[o]
    votes = defaultdict(float)
    for m in mass.values():
        for o, v in m.items():
            votes[o] += v
    # 每个选项（划分）先验都是 1/4，零假设下似然比为 1：P(o) ∝ ρ0 + Σ_H π(H)·LR_H(o)
    tot = RHO0 * len(letters) + sum(votes.values())
    scores = {o: (RHO0 + votes[o]) / tot for o in letters}
    rules = sorted(((a, T, sum(m.values()) / tot, max(m, key=m.get)) for (a, T), m in mass.items() if m), key=lambda r: -r[2])
    out = dict(scores=scores, answer=max(scores, key=scores.get), p_null=RHO0 * len(letters) / tot,
               rules=[(a, T, round(p, 4), o) for a, T, p, o in rules[:top]])
    if ret_mass:
        out['mass'] = {k: dict(m) for k, m in mass.items()}
        out['tot'] = tot
    return out
