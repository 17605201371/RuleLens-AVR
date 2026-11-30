import numpy as np


def thin_gh(m):
    """Guo–Hall（1989）细化：对斜线不会整段删掉。邻域编号同 Zhang–Suen（P2 上，顺时针）。"""
    img = np.pad(m.astype(np.uint8), 1).astype(bool)
    while True:
        changed = False
        for it in (0, 1):
            p = img
            P2, P3, P4, P5 = p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:], p[2:, 2:]
            P6, P7, P8, P9 = p[2:, 1:-1], p[2:, :-2], p[1:-1, :-2], p[:-2, :-2]
            C = ((~P2 & (P3 | P4)).astype(np.int8) + (~P4 & (P5 | P6)) + (~P6 & (P7 | P8)) + (~P8 & (P9 | P2)))
            N1 = ((P9 | P2).astype(np.int8) + (P3 | P4) + (P5 | P6) + (P7 | P8))
            N2 = ((P2 | P3).astype(np.int8) + (P4 | P5) + (P6 | P7) + (P8 | P9))
            N = np.minimum(N1, N2)
            M = ((P2 | P3 | ~P5) & P4) if it == 0 else ((P6 | P7 | ~P9) & P8)
            rm = p[1:-1, 1:-1] & (C == 1) & (N >= 2) & (N <= 3) & ~M
            if rm.any():
                img[1:-1, 1:-1][rm] = False; changed = True
        if not changed:
            return img[1:-1, 1:-1]
