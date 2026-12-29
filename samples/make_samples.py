"""Draws the three reference images used by the examples and the accuracy tests.

They are synthetic on purpose: every true dimension is known, so the tests can
measure the reconstruction error in millimetres (see truth.json).
"""
import json, math, os
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
SS = 3            # supersampling
PXMM = 0.55       # final pixels per millimetre
M = 260           # wall margin around the partition, mm


class Sheet:
    def __init__(self, w, h, wall):
        self.w, self.h = w, h
        self.k = PXMM * SS
        self.im = Image.new("RGB", (int((w + 2 * M) * self.k), int((h + 2 * M) * self.k)), wall)
        self.d = ImageDraw.Draw(self.im)

    def p(self, x, y):                       # mm, origin bottom-left of the partition
        return ((x + M) * self.k, (self.h - y + M) * self.k)

    def rect(self, x0, y0, x1, y1, c):
        a, b = self.p(x0, y1), self.p(x1, y0)
        self.d.rectangle([a[0], a[1], b[0] - 1, b[1] - 1], fill=c)

    def poly(self, pts, c):
        self.d.polygon([self.p(*q) for q in pts], fill=c)

    def disc(self, x, y, r, c):
        a, b = self.p(x - r, y + r), self.p(x + r, y - r)
        self.d.ellipse([a[0], a[1], b[0], b[1]], fill=c)

    def save(self, name, seed=0, light=14, noise=2.2):
        im = self.im.resize((self.im.width // SS, self.im.height // SS), Image.LANCZOS)
        a = np.asarray(im).astype(np.float32)
        h, w = a.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        a += (light * (1 - (xx / w + yy / h)))[..., None]     # uneven room light
        a += np.random.default_rng(seed).normal(0, noise, a.shape)
        path = os.path.join(HERE, name)
        Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(path, quality=93)
        return path


def metal():
    W, H, f, m = 2400, 2400, 60, 40
    wall, c = (222, 219, 213), (38, 38, 41)
    s = Sheet(W, H, wall)
    s.rect(0, 0, W, H, c); s.rect(f, f, W - f, H - f, wall)
    for x in (640, 1500): s.rect(x - m / 2, f, x + m / 2, H - f, c)          # mullions
    s.rect(f, 1700 - m / 2, 620, 1700 + m / 2, c)
    s.rect(f, 800 - m / 2, 620, 800 + m / 2, c)
    s.rect(1520, 1200 - m / 2, W - f, 1200 + m / 2, c)
    cx, cy, R = 1070, 1200, 410                                              # ring touching both mullions
    s.disc(cx, cy, R + m / 2, c); s.disc(cx, cy, R - m / 2, wall)
    s.save("metal_partition.jpg", 1)
    return dict(width=W, height=H, frame=f, mullion=m, ring_radius=R, mullion_x=[640, 1500], kind="metal")


def glass():
    W, H, f, m = 3000, 2400, 50, 50
    wall, c, g = (236, 233, 226), (120, 122, 126), (186, 211, 212)
    s = Sheet(W, H, wall)
    s.rect(0, 0, W, H, c)
    xs, ys = [0, 1000, 1950, W], [0, 2000, H]
    panes = []
    for i in range(3):
        x0 = xs[i] + (f if i == 0 else m / 2); x1 = xs[i + 1] - (f if i == 2 else m / 2)
        for y0, y1 in ((f, 2000 - m / 2), (2000 + m / 2, H - f)):
            s.rect(x0, y0, x1, y1, g); panes.append([x0, y0, x1, y1])
    # soft diagonal reflections, only on the glass
    lay = Image.new("L", s.im.size, 0); d = ImageDraw.Draw(lay)
    for i in range(3):
        x = xs[i] + 250
        d.polygon([s.p(x, f), s.p(x + 160, f), s.p(x + 560, 1900), s.p(x + 400, 1900)], fill=70)
    lay = lay.filter(ImageFilter.GaussianBlur(60))
    mask = Image.new("L", s.im.size, 0); d = ImageDraw.Draw(mask)
    for x0, y0, x1, y1 in panes:
        a, b = s.p(x0, y1), s.p(x1, y0); d.rectangle([*a, b[0] - 1, b[1] - 1], fill=255)
    lay = Image.fromarray((np.asarray(lay).astype(float) * (np.asarray(mask) > 0)).astype(np.uint8))
    s.im.paste(Image.new("RGB", s.im.size, (250, 252, 252)), (0, 0), lay)
    s.save("glass_partition.jpg", 2, light=8)
    return dict(width=W, height=H, frame=f, mullion=m, panes=panes, kind="glass")


def leaf(cx, cy, L, B, ang, n=60):
    t = np.linspace(0, 1, n); half = B * np.sin(math.pi * t) ** 0.9 / 2
    up = np.c_[(t - .5) * L, half]; dn = np.c_[(t[::-1] - .5) * L, -half[::-1]]
    q = np.r_[up, dn[1:-1]]; a = math.radians(ang)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return (q @ R.T + [cx, cy]).tolist()


def cnc():
    W, H, f = 1200, 2400, 50
    wall, fr, pn = (228, 226, 221), (34, 34, 37), (164, 92, 52)
    s = Sheet(W, H, wall)
    s.rect(0, 0, W, H, fr); s.rect(f, f, W - f, H - f, pn)
    leaves, discs = [], []
    for r in range(6):
        for k in range(3):
            cx, cy = 260 + 340 * k, 270 + 372 * r
            leaves.append(leaf(cx, cy, 330, 120, 40 if (r + k) % 2 else 140))
            if k < 2 and r < 5: discs.append([cx + 170, cy + 186, 42])
    for q in leaves: s.poly(q, wall)
    for d in discs: s.disc(*d, wall)
    s.save("cnc_partition.jpg", 3)
    return dict(width=W, height=H, frame=f, leaves=leaves, discs=discs, kind="cnc")


def perspective():
    im = cv2.imread(os.path.join(HERE, "metal_partition.jpg")); h, w = im.shape[:2]
    # a real pinhole view: camera turned 24 degrees to the side
    foc, a = 1.25 * w, math.radians(24)
    R = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    q = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    X = np.c_[q - [w / 2, h / 2], np.zeros(4)] @ R.T + [0, 0, foc * 1.12]
    d = np.float32(X[:, :2] / X[:, 2:] * foc + [w / 2, h / 2])
    out = cv2.warpPerspective(im, cv2.getPerspectiveTransform(q, d), (w, h), flags=cv2.INTER_AREA,
                              borderValue=(213, 219, 222))
    # the wall simply continues past the photographed patch
    mk = cv2.warpPerspective(np.full((h, w), 255, np.uint8), cv2.getPerspectiveTransform(q, d), (w, h))
    out = cv2.inpaint(out, (cv2.erode(mk, np.ones((5, 5))) < 255).astype(np.uint8), 3, cv2.INPAINT_TELEA)
    cv2.imwrite(os.path.join(HERE, "metal_partition_angled.jpg"), out, [1, 93])


if __name__ == "__main__":
    t = dict(metal_partition=metal(), glass_partition=glass(), cnc_partition=cnc())
    perspective()
    json.dump(t, open(os.path.join(HERE, "truth.json"), "w"))
