import numpy as np
from PIL import Image
from PIL import ImageDraw


CROP = 336


RING = 0.30


Q_NODE = ('这是一张线条图的局部放大图。请看红圈中心处的黑色线条，它们是怎样相接的？\n'
          'A. 两条线交叉，各自穿过对方（X 形）\n'
          'B. 一条线的端点落在另一条线的中间（T 形）\n'
          'C. 两条线的端点相接，形成一个拐角\n'
          'D. 两条线相切，只碰到一下，没有穿过\n'
          'E. 三条或更多条线交于这一点\n'
          'F. 这里没有两条线相接，只有一条线经过\n'
          '只回答一个字母。')


Q_SEG = ('这是一张线条图的局部放大图。红圈里经过中心的那段黑色线条是直线还是曲线？\n'
         'A. 直线\nB. 曲线（圆或弧线的一部分）\n只回答一个字母。')


def _crop(im448, cx, cy, W):
    """以 (cx, cy) 为中心切边长 W 的方块（越界补白），放大到 CROP，画红圈。"""
    g = np.asarray(im448.convert('L'))
    H, Wd = g.shape
    pad = int(W) + 2
    gp = np.pad(g, pad, constant_values=255)
    x0, y0 = int(round(cx - W / 2)) + pad, int(round(cy - W / 2)) + pad
    c = gp[y0:y0 + int(W), x0:x0 + int(W)]
    im = Image.fromarray(c).resize((CROP, CROP), Image.BICUBIC).convert('RGB')
    d = ImageDraw.Draw(im)
    r = RING * CROP
    d.ellipse((CROP / 2 - r, CROP / 2 - r, CROP / 2 + r, CROP / 2 + r), outline=(230, 0, 0), width=3)
    return im


def _load448(path):
    im = Image.open(path).convert('L')
    s = 448 / max(im.size)
    return im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.BICUBIC) if abs(s - 1) > 1e-3 else im
