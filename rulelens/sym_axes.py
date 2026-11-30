import math
import cv2
import numpy as np


TOL = 0.01


MERGE_DEG = 4


CAP = 12


def axes_from_mask(M, tol=TOL, step=1.0, return_profile=False, n_pts=4000, shift_step=1.0, return_angles=False):
    """n_pts、shift_step 是速度和精度的折中：默认值是标定时用的；整题求解用 n_pts=1500、shift_step=2（快约 6 倍）。"""
    ys, xs = np.nonzero(M)
    if len(xs) < 20:
        return None
    if len(xs) > n_pts:
        k = np.random.default_rng(0).choice(len(xs), n_pts, replace=False); xs, ys = xs[k], ys[k]
    P = np.stack([xs, ys], 1).astype(np.float64)
    c = P.mean(0)
    size = max(np.ptp(P[:, 0]), np.ptp(P[:, 1]), 1.0)
    dt = cv2.distanceTransform((~M.astype(bool)).astype(np.uint8), cv2.DIST_L2, 3)
    H, W = M.shape
    ths = np.arange(0, 180, step)
    prof = []
    # 像素墨迹的重心会因为线宽渲染不均而偏几个像素，所以轴的位置在重心附近 ±8 像素内再搜一遍
    shifts = np.arange(-8, 8.5, shift_step)
    for th in ths:
        nrm = np.array([-math.sin(math.radians(th)), math.cos(math.radians(th))])
        proj = (P - c) @ nrm
        best = 1e9
        for s in shifts:
            R = P - 2 * (proj - s)[:, None] * nrm
            xi, yi = np.round(R[:, 0]).astype(int), np.round(R[:, 1]).astype(int)
            inside = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
            d = np.full(len(R), 30.0)
            d[inside] = np.minimum(dt[yi[inside], xi[inside]], 30.0)
            # 判据：翻转后偏离原墨迹超过 max(4 像素, 图形尺寸 2%) 的点所占比例。
            # 用比例而不用平均距离，是为了不让大的对称部分把小的不对称零件“稀释”掉
            best = min(best, float((d > max(4.0, 0.02 * size)).mean()))
        prof.append(best)
    prof = np.array(prof); n = len(prof)
    mins = [i for i in range(n) if prof[i] <= tol and prof[i] <= prof[i - 1] and prof[i] <= prof[(i + 1) % n]]
    axes = []
    for i in mins:   # 合并相邻极小值（环形）
        if axes and min(abs(ths[i] - ths[axes[-1]]), 180 - abs(ths[i] - ths[axes[-1]])) <= MERGE_DEG:
            if prof[i] < prof[axes[-1]]:
                axes[-1] = i
            continue
        axes.append(i)
    if len(axes) >= 2 and min(abs(ths[axes[0]] - ths[axes[-1]]), 180 - abs(ths[axes[0]] - ths[axes[-1]])) <= MERGE_DEG:
        axes.pop()
    out = None if len(axes) > CAP else len(axes)
    if return_angles:          # 各条轴的方向（度，0 = 水平，90 = 竖直；图像 y 向下，所以 45 是“\”方向）
        return out, [float(ths[i]) for i in axes]
    return (out, prof) if return_profile else out


def center_from_mask(a, tol=TOL):
    """中心对称：墨迹绕重心（附近 ±6 像素）转 180° 后，偏离原墨迹超过 max(4 像素, 尺寸 2%) 的点不超过 tol。"""
    ys, xs = np.nonzero(a)
    if len(xs) < 20:
        return False
    P = np.stack([xs, ys], 1).astype(float); c = P.mean(0)
    size = max(np.ptp(xs), np.ptp(ys), 1.0)
    dt = cv2.distanceTransform((~a.astype(bool)).astype(np.uint8), cv2.DIST_L2, 3)
    best = 1.0
    for sx in range(-6, 7, 2):
        for sy in range(-6, 7, 2):
            R = 2 * (c + (sx, sy)) - P
            xi, yi = np.round(R[:, 0]).astype(int), np.round(R[:, 1]).astype(int)
            ok = (xi >= 0) & (xi < a.shape[1]) & (yi >= 0) & (yi < a.shape[0])
            d = np.full(len(R), 30.0); d[ok] = dt[yi[ok], xi[ok]]
            best = min(best, float((d > max(4.0, 0.02 * size)).mean()))
    return best <= tol
