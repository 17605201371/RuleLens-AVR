"""求解：逐格读数 → 各属性的规律质量 → 属性权重与广镜门控 → 选项得分与答案。"""
import json
import re
from pathlib import Path

import numpy as np

from . import rules as W, scene_graph as SG

DATA = Path(__file__).resolve().parents[1] / 'data'
FAMILIES = ['交点', '对称', '曲直', '笔画', '线', '部件', '面', '黑白']
_FAM = (('笔画', '^strokes'), ('曲直','^(curves|curvy|cl_cross|d_cl_cross|f_curved|f_mixed|f_nstraight|f_max_curvy|f_min_curvy|inner_curves|e_int_c|e_int_s)'), ('交点','^(crossings|tangents|inner_cross|frame_contacts)'),('对称','^(sym_|ax_|f_max_sym|has_sym|pp_axis)'), ('黑白','^(black|white|bw_|k_|w_|bl_|fs_p)'),('线','^(lines|l_|d_lines|right|inner_lines|frame_sides|n_ends|open_type)'), ('面','^(regions|f_|e_int|has_region|n_like|fmm|fmin|convex|d_regions|d_curves)'),('部件','^(parts|c_|el|all_)'))


def family(a):
    """属性所属的属性族（0–7）。"""
    for f, p in _FAM:
        if re.search(p, a):
            return FAMILIES.index(f)
    return -1


def question(layout, cells):
    if layout['kind'] == 'group':
        return dict(kind='group', partitions={k: tuple(v) for k, v in layout['partitions'].items()}), dict(items=[cells[f'g{i + 1}'] for i in range(len(layout['items']))])
    return dict(kind=layout['kind'], qpos=layout['qpos'], stem=layout['stem']), \
        dict(stem=[None if s['q'] else cells[f's{i}'] for i, s in enumerate(layout['stem'])], options={o: cells[o] for o in layout['options']})


class RuleLens:
    def __init__(self, models=DATA / 'models'):
        models = Path(models)
        cal = json.load(open(models / 'solver_calibration.json'))
        W.enable_v3()
        W.enable_v4()
        for a in SG.CYC:
            W.CYCLIC[a] = W.CYCLIC['sym_angle']
        W.NUMERIC[:], W.CATEG[:] = cal['numeric'], cal['categorical']
        W.ATTR_T.update(cal['attribute_templates'])
        self.prior_attrs, self.aw, self.eta, self.base = cal['attrs'], cal['aw'], cal['eta'], {}
        for a, r in cal['base'].items():
            p = W.BaseRate.__new__(W.BaseRate)
            p.p, p.floor, p.numeric, p.par, p._s3 = dict(map(tuple, r['probabilities'])), r['floor'], r['numeric'], r['parity'], None
            self.base[a] = p
        w = json.load(open(models / 'weights_rulelens.json'))
        self.attrs, self.w = w['attrs'], np.asarray(w['w'], float)
        z = np.load(models / 'gate_rulelens.npz')
        self.gate = {k: z[k] for k in z.files}
        self.fam = np.array([family(a) for a in self.attrs])

    def masses(self, layout, cells):
        """(4 选项 × 属性) 的规律质量。"""
        q, d = question(layout, cells)
        s = W.solve(q, d, attrs=self.prior_attrs, aw=self.aw, eta=self.eta, base=self.base, ret_mass=True)
        U, ix = np.zeros((4, len(self.attrs))), {a: j for j, a in enumerate(self.attrs)}
        for (a, _), m in s['mass'].items():
            if a in ix:
                U[:, ix[a]] += [m.get(o, 0.) for o in 'ABCD']
        return U

    def gate_factor(self, feature):
        if feature is None:
            return np.ones(len(self.attrs))
        g = self.gate
        x = (np.asarray(feature, np.float64)[None] - g['mean']) / g['std']
        p = 1 / (1 + np.exp(-(x @ g['coef'].T + g['bias'])))
        gw = np.clip(p / g['prior'], .1, 1.)[0]
        return np.where(self.fam >= 0, gw[np.maximum(self.fam, 0)], 1.)

    def solve(self, layout, cells, feature=None):
        """返回答案、选项得分，以及所选答案的得分在各属性上的分解。"""
        C = self.masses(layout, cells) * self.gate_factor(feature) * self.w
        s = C.sum(1)
        o = int(s.argmax())
        top = np.argsort(-C[o])[:5]
        return dict(answer='ABCD'[o], scores=s.tolist(), trace=[(self.attrs[j], float(C[o, j])) for j in top if C[o, j] > 0])
