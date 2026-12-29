"""Find the partition in the photo: background model, silhouette, perspective."""
import cv2
import numpy as np
from scipy import ndimage as ndi
from .normalize import lab, denoise


class Background:
    """Colour of what surrounds the partition: smooth surface, or a few flat colours."""

    def __init__(self, L):
        h, w = L.shape[:2]
        b = max(4, int(0.012 * max(h, w)))
        m = np.zeros((h, w), bool)
        m[:b] = m[-b:] = True
        m[:, :b] = m[:, -b:] = True
        yy, xx = np.nonzero(m)
        px = L[m]
        A = self._basis(xx / w, yy / h)
        W = np.ones(len(px))
        for _ in range(8):                                   # robust fit
            c = np.linalg.lstsq(A * W[:, None], px * W[:, None], rcond=None)[0]
            r = np.linalg.norm(px - A @ c, axis=1)
            W = 1 / np.maximum(1, r / max(1.0, 1.5 * np.median(r)))
        self.coef, self.shape = c, (h, w)
        self.noise = float(np.percentile(r, 80))
        self.centres = None
        self.uniform = self.noise < 7
        if not self.uniform:
            z = px[np.random.default_rng(0).choice(len(px), min(6000, len(px)), replace=False)].astype(np.float32)
            _, lb, ce = cv2.kmeans(z, 4, None, (3, 40, 0.3), 3, cv2.KMEANS_PP_CENTERS)
            n = np.bincount(lb.ravel(), minlength=4) / len(z)
            self.centres = ce[n > 0.08]

    @staticmethod
    def _basis(x, y):
        return np.stack([np.ones_like(x), x, y, x * y, x * x, y * y], -1)

    def surface(self):
        h, w = self.shape
        yy, xx = np.mgrid[0:h, 0:w]
        return (self._basis(xx / w, yy / h) @ self.coef).astype(np.float32)

    def distance(self, L):
        if self.centres is None:
            return np.linalg.norm(L - self.surface(), axis=2)
        return np.min([np.linalg.norm(L - c, axis=2) for c in self.centres], axis=0)


def _keep_main(mask, frac=0.012):
    n, lb, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    if n < 2:
        return mask
    # judge by the filled extent, so a thin frame is not beaten by a solid blob
    ext = st[1:, 2].astype(float) * st[1:, 3]
    keep = 1 + np.nonzero(ext > frac * ext.max())[0]
    return np.isin(lb, keep)


def silhouette(bgr, ai_mask=None, full_image=False):
    """Returns dict(mask=foreground incl. see-through holes as False, bg, method, confidence)."""
    L = lab(denoise(bgr))
    h, w = L.shape[:2]
    bg = Background(L)
    if full_image:
        return dict(mask=np.ones((h, w), bool), bg=bg, method="whole image", confidence=1.0)
    if ai_mask is not None:
        return dict(mask=_keep_main(ai_mask.astype(bool)), bg=bg, method="SAM 2", confidence=0.85)
    D = bg.distance(L)
    thr = max(9.0, 3.2 * bg.noise)
    fg = _keep_main(ndi.binary_opening(D > thr, iterations=1))
    cover = ndi.binary_fill_holes(fg).mean()
    if bg.uniform and 0.03 < cover < 0.97:
        # Tight crop: the "background" we sampled was really the frame itself
        ys, xs = np.nonzero(fg)
        marg = np.array([xs.min(), w - 1 - xs.max(), ys.min(), h - 1 - ys.max()], float)
        n = cv2.connectedComponents(fg.astype(np.uint8))[0] - 1
        if marg.max() < 0.07 * max(h, w) and marg.min() > 2 and marg.max() < 3 * marg.min() \
                and _touches_border_uniform(L, bg) and np.median(L[~fg][:, 0]) < np.median(L[fg][:, 0]) - 12 and n >= 1:
            return dict(mask=np.ones((h, w), bool), bg=bg, method="whole image (tight crop)", confidence=0.6)
        return dict(mask=fg, bg=bg, method="background colour", confidence=0.95)
    fr = _by_frame_colour(L)
    if fr is not None:
        return dict(mask=fr, bg=bg, method="frame colour", confidence=0.7)
    # busy surroundings: GrabCut seeded by a central rectangle
    gc = np.full((h, w), cv2.GC_PR_FGD, np.uint8)
    b = max(3, int(0.02 * max(h, w)))
    gc[:b] = gc[-b:] = cv2.GC_BGD
    gc[:, :b] = gc[:, -b:] = cv2.GC_BGD
    s = 500 / max(h, w)
    sm = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    g2 = cv2.resize(gc, (sm.shape[1], sm.shape[0]), interpolation=cv2.INTER_NEAREST)
    try:
        cv2.grabCut(sm, g2, None, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_MASK)
        m = np.isin(g2, (1, 3))
    except cv2.error:
        m = np.zeros(g2.shape, bool)
    if m.mean() < 0.03:
        m[:] = True
    m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    return dict(mask=_keep_main(m), bg=bg, method="GrabCut estimate", confidence=0.35)


def _by_frame_colour(L):
    """In a busy photo, look for one evenly coloured structure that encloses a large area."""
    h, w = L.shape[:2]
    z = L[::4, ::4].reshape(-1, 3).astype(np.float32)
    _, lb, ce = cv2.kmeans(z, 8, None, (3, 40, .3), 3, cv2.KMEANS_PP_CENTERS)
    best, score = None, 0
    for c in ce:
        m = ndi.binary_opening(np.linalg.norm(L - c, axis=2) < 17)
        n, l2, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=4)
        for i in 1 + np.argsort(-st[1:, 2] * st[1:, 3].astype(float))[:3]:
            if i >= n or st[i, 2] * st[i, 3] < .12 * h * w:
                continue
            if st[i, 0] < 2 and st[i, 0] + st[i, 2] > w - 3 and st[i, 1] < 2:
                continue                                      # wall, ceiling or floor
            f = ndi.binary_fill_holes(l2 == i)
            ys, xs = np.nonzero(f)
            hull = cv2.contourArea(cv2.convexHull(np.c_[xs, ys].astype(np.int32)))
            solid = f.sum() / max(hull, 1)
            even = 1 / (1 + L[l2 == i].std(0).sum() / 10)
            s = f.mean() * (solid > .9) * even * (1.6 if st[i, 4] < .7 * f.sum() else 1)
            if s > score:
                best, score = f, s
    return best


def _touches_border_uniform(L, bg):
    return bg.noise < 5


# ------------------------------------------------------------ perspective ---

def _line_fit(p):
    c = p.mean(0)
    d = np.linalg.svd(p - c, full_matrices=False)[2][0]
    return c, d


def _cross(l1, l2):
    (a, u), (b, v) = l1, l2
    M = np.array([u, -v]).T
    if abs(np.linalg.det(M)) < 1e-6:
        return None
    return a + np.linalg.solve(M, b - a)[0] * u


def auto_quad(mask):
    """Four corners of the partition when its outline really is four-sided, else None."""
    pts = np.argwhere(mask)[:, ::-1].astype(np.float32)
    if len(pts) < 50:
        return None
    hull = cv2.convexHull(pts)
    area = cv2.contourArea(hull)
    quad = None
    for e in np.linspace(0.01, 0.12, 40):
        q = cv2.approxPolyDP(hull, e * cv2.arcLength(hull, True), True)
        if len(q) == 4:
            quad = q[:, 0].astype(float)
            break
    if quad is None:
        return None
    # sub-pixel: refit each side to the outermost mask pixels along it
    filled = ndi.binary_fill_holes(mask)
    cs, _ = cv2.findContours(filled.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cont = np.concatenate([c[:, 0] for c in cs]).astype(float)
    lines, bad = [], 0
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        d = b - a
        n = np.linalg.norm(d)
        d /= n
        t = (cont - a) @ d
        o = np.abs((cont - a) @ [-d[1], d[0]])
        s = cont[(t > .06 * n) & (t < .94 * n) & (o < 0.012 * n + 2)]
        if len(s) < 0.45 * n:
            bad += 1
            lines.append((a, d))
            continue
        c, u = _line_fit(s)
        r = np.abs((s - c) @ [-u[1], u[0]])
        lines.append(_line_fit(s[r <= np.percentile(r, 85) + .3]))
    if bad > 1:
        return None
    q = [_cross(lines[i - 1], lines[i]) for i in range(4)]
    if any(x is None for x in q):
        return None
    q = np.array(q)
    if area / max(cv2.contourArea(q.astype(np.float32)), 1) < 0.965:
        return None                                          # arched / round outline
    return order_quad(q)


def order_quad(q):
    """top-left, top-right, bottom-right, bottom-left"""
    q = np.asarray(q, float)
    a = np.argsort(np.arctan2(*(q - q.mean(0)).T[::-1]))
    q = q[a]
    return np.roll(q, -int(np.argmin(q.sum(1))), axis=0)


def quad_aspect(q, shape):
    """True width/height of a rectangle seen in perspective (principal point = centre)."""
    side = lambda i, j: np.linalg.norm(q[i] - q[j])
    simple = (side(0, 1) + side(3, 2)) / (side(0, 3) + side(1, 2))
    c = np.array([shape[1] / 2, shape[0] / 2])
    m1, m2, m4, m3 = [np.append(p - c, 1.0) for p in q]      # tl tr br bl
    k2 = np.dot(np.cross(m1, m4), m3) / np.dot(np.cross(m2, m4), m3)
    k3 = np.dot(np.cross(m1, m4), m2) / np.dot(np.cross(m3, m4), m2)
    n2, n3 = k2 * m2 - m1, k3 * m3 - m1
    if abs(n2[2]) < 2e-2 or abs(n3[2]) < 2e-2:               # nearly one-point view
        # vertical or horizontal vanishing point at infinity: use a typical lens
        f2 = (1.15 * max(shape)) ** 2
    else:
        f2 = -(n2[0] * n3[0] + n2[1] * n3[1]) / (n2[2] * n3[2])
        if not (0.4 * max(shape)) ** 2 < f2 < (6 * max(shape)) ** 2:
            f2 = (1.15 * max(shape)) ** 2
    A = np.diag([1 / f2, 1 / f2, 1.0])
    r = float(np.sqrt((n2 @ A @ n2) / (n3 @ A @ n3)))
    return r if 0.4 < r / simple < 2.5 else float(simple)


def rectify(bgr, quad, margin=0.05, aspect=None):
    q = order_quad(quad)
    asp = aspect or quad_aspect(q, bgr.shape[:2])
    hh = max(np.linalg.norm(q[0] - q[3]), np.linalg.norm(q[1] - q[2]))
    ww = max(hh * asp, np.linalg.norm(q[0] - q[1]))
    hh = ww / asp
    s = min(1.0, 2200 / max(ww, hh))
    ww, hh = ww * s, hh * s
    m = margin * max(ww, hh)
    dst = np.float32([[m, m], [m + ww, m], [m + ww, m + hh], [m, m + hh]])
    H = cv2.getPerspectiveTransform(np.float32(q), dst)
    out = cv2.warpPerspective(bgr, H, (int(round(ww + 2 * m)), int(round(hh + 2 * m))),
                              flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return out, H


def is_skewed(q, tol=0.006):
    q = order_quad(q)
    s = max(np.ptp(q[:, 0]), np.ptp(q[:, 1]))
    dev = max(abs(q[0, 0] - q[3, 0]), abs(q[1, 0] - q[2, 0]), abs(q[0, 1] - q[1, 1]), abs(q[3, 1] - q[2, 1]))
    return dev / s > tol
