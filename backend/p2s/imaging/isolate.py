"""Find the partition in the photo: background model, silhouette, perspective."""
import cv2
import numpy as np
from scipy import ndimage as ndi
from .normalize import lab, denoise, fill_holes


def _len(d):
    return np.sqrt(np.einsum("...i,...i->...", d, d))


def _gradient(L):
    g = cv2.GaussianBlur(L, (0, 0), 1.0)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, scale=.125), cv2.Sobel(g, cv2.CV_32F, 0, 1, scale=.125)
    return np.sqrt(np.einsum("...i,...i->...", gx, gx) + np.einsum("...i,...i->...", gy, gy))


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
        k = max(1, len(px) // 6000)
        px, A = px[::k], A[::k]
        W = W[::k]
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
        if getattr(self, "_s", None) is None:                 # smooth: work it out small, then enlarge
            yy, xx = np.mgrid[0:65, 0:65] / 64.0
            s = (self._basis(xx, yy) @ self.coef).astype(np.float32)
            mx, my = np.meshgrid(np.arange(w, dtype=np.float32) * 64 / w, np.arange(h, dtype=np.float32) * 64 / h)
            self._s = cv2.remap(s, mx, my, cv2.INTER_LINEAR)
        return self._s

    def distance(self, L):
        if self.centres is None:
            return _len(L - self.surface())
        return np.min([_len(L - np.float32(c)) for c in self.centres], axis=0)


def _keep_main(mask, frac=0.012):
    n, lb, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    if n < 2:
        return mask
    # judge by the filled extent, so a thin frame is not beaten by a solid blob
    ext = st[1:, 2].astype(float) * st[1:, 3]
    keep = 1 + np.nonzero(ext > frac * ext.max())[0]
    return np.isin(lb, keep)


def silhouette(bgr, ai_mask=None, full_image=False, L=None):
    """Returns dict(mask=foreground incl. see-through holes as False, bg, method, confidence)."""
    L = lab(denoise(bgr)) if L is None else L
    h, w = L.shape[:2]
    bg = Background(L)
    if full_image:
        return dict(mask=np.ones((h, w), bool), bg=bg, method="whole image", confidence=1.0)
    if ai_mask is not None:
        return dict(mask=_keep_main(ai_mask.astype(bool)), bg=bg, method="SAM 2", confidence=0.85)
    D = bg.distance(L)
    thr = max(9.0, 3.2 * bg.noise)
    fg = cv2.morphologyEx((D > thr).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    if bg.uniform and fg.any():                               # halo and compression ripples round the outline
        firm = fill_holes(_keep_main(D > max(thr, .3 * float(np.median(D[fg][::7])))))
        # shadows and watermarks are much fainter than the partition that casts or carries them
        hard = fill_holes(_keep_main(D > max(thr, .5 * float(np.percentile(D[fg][::7], 88)))))
        hard = cv2.dilate(hard.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        if hard.sum() > .72 * firm.sum():                     # real metal ends on a crisp edge, a shadow fades out
            gr = _gradient(L)
            crisp = cv2.dilate((gr > max(1.6, 5 * float(np.median(gr[::3, ::3])))).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            lost = firm & ~hard
            n, lb = cv2.connectedComponents(lost.astype(np.uint8), connectivity=4)
            out = lost & (cv2.erode(np.pad(firm.astype(np.uint8), 1), np.ones((3, 3), np.uint8))[1:-1, 1:-1] == 0)
            tot, hit = np.bincount(lb[out], minlength=n), np.bincount(lb[out & crisp], minlength=n)
            real = (hit > .6 * np.maximum(tot, 1)) & (np.bincount(lb[cv2.erode(lost.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0], minlength=n) > 0)
            real[0] = False
            firm = hard | real[lb]
        fg = fg & firm
    if bg.uniform and fg.any():                               # lamp glow on the wall has no edge where it starts
        strong = float(np.median(D[fg][::7]))
        gr = _gradient(L)
        flat = ((gr < max(1.2, 4 * float(np.median(gr[::3, ::3])))) & (D < .45 * strong)).astype(np.uint8)
        n, lb = cv2.connectedComponents(flat, connectivity=4)
        body = fill_holes(fg)
        out = np.zeros(n, bool)
        out[np.unique(lb[~body])] = True
        out[0] = False
        glow = cv2.dilate((out[lb] & fg).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        glow &= D < .6 * strong
        if .004 < glow.sum() / fg.sum() < .8:
            fg = cv2.morphologyEx((fg & ~glow).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    if bg.uniform:                                            # parts that nearly match the wall, joined to parts that do not
        weak = cv2.morphologyEx((D > max(4.5, 2.0 * bg.noise)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        body = fill_holes(fg)
        extra = (weak > 0) & ~body
        n, lb, st, _ = cv2.connectedComponentsWithStats(extra.astype(np.uint8), connectivity=4)
        if n > 1:                                             # keep only patches that end on a real edge, not a glow
            near = cv2.dilate((gr > max(1.6, 4 * np.median(gr[::3, ::3]), 1.5 * bg.noise)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            out = extra & (cv2.erode((extra | body).astype(np.uint8), np.ones((3, 3), np.uint8)) == 0)
            tot, hit = np.bincount(lb[out], minlength=n), np.bincount(lb[out & near], minlength=n)
            thick = np.bincount(lb[cv2.erode(extra.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0], minlength=n)
            ok = (st[:, 4] > 150) & (thick > .15 * st[:, 4]) & (hit > .85 * tot) & (st[:, 4] < .4 * body.sum())
            ok[0] = False
            fg = fg | ok[lb]
    fg = _keep_main(fg)
    if bg.uniform and fg.any():                               # faint bumps on the outline are light on the wall; legs are not faint
        body = fill_holes(fg)
        k = max(9, int(.05 * max(np.ptp(np.nonzero(body.any(1))[0]), np.ptp(np.nonzero(body.any(0))[0])))) | 1
        bump = body & (cv2.morphologyEx(np.pad(body.astype(np.uint8), k), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))[k:-k, k:-k] == 0)
        n, lb, st, _ = cv2.connectedComponentsWithStats(bump.astype(np.uint8), connectivity=4)
        strong = float(np.percentile(D[fg][::7], 88))
        for i in range(1, min(n, 200)):
            x, y, bw, bh, a = st[i]
            if a > 60 and np.median(D[y:y + bh, x:x + bw][lb[y:y + bh, x:x + bw] == i]) < .5 * strong:
                fg[y:y + bh, x:x + bw][lb[y:y + bh, x:x + bw] == i] = False
        fg = _keep_main(fg)
    if bg.uniform:
        n, lb, st, _ = cv2.connectedComponentsWithStats(fill_holes(fg).astype(np.uint8), connectivity=8)
        big = 1 + np.nonzero(st[1:, 4] > .3 * st[1:, 4].max())[0] if n > 1 else []
        if len(big) > 1:                                      # several units: each has its own outline
            for i in big:
                one = fg & (lb == i)
                fg = (fg & ~one) | _complete_rectangle(one, L)
        else:
            fg = _complete_rectangle(fg, L)
    cover = fill_holes(fg).mean()
    if bg.uniform and 0.03 < cover < 0.97:
        # Tight crop: the "background" we sampled was really the frame itself
        ys, xs = np.nonzero(fg)
        marg = np.array([xs.min(), w - 1 - xs.max(), ys.min(), h - 1 - ys.max()], float)
        n, _, st, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=4)
        n -= 1
        ext = st[1:, 2].astype(float) * st[1:, 3]
        if n >= 8 and ext.max() < .2 * h * w and np.ptp(xs) > .6 * w and np.ptp(ys) > .6 * h:
            return dict(mask=np.ones((h, w), bool), bg=bg, method="whole image", confidence=0.8)     # many separate holes in a sheet that fills the picture
        if marg.max() < 0.07 * max(h, w) and marg.min() > 2 and marg.max() < 3 * marg.min() \
                and _touches_border_uniform(L, bg) and np.median(L[~fg][::7, 0]) < np.median(L[fg][::7, 0]) - 12 and n >= 1:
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


def _complete_rectangle(fg, L):
    """Glare can make part of a frame vanish into the wall. If the rest is clearly a rectangle and a
    faint line still runs along the missing part, close the rectangle."""
    body = fill_holes(fg)
    # extent of the body itself: a speck of watermark beside it does not count
    ys, xs = (np.nonzero((m := body.sum(a)) > .12 * m.max())[0] for a in (1, 0))
    if not len(ys) or not body.any():
        return fg
    y0, y1, x0, x1 = ys[0], ys[-1], xs[0], xs[-1]
    share = body[y0:y1 + 1, x0:x1 + 1].mean()
    if not .6 < share < .985 or min(y1 - y0, x1 - x0) < 60:
        return fg
    gr = _gradient(L)
    line = cv2.dilate((gr > max(.45, 3 * np.median(gr[::3, ::3]))).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    miss = seen = 0
    shares = []
    for has, ln in ((body[y0:y0 + 5, x0:x1 + 1].any(0), line[max(y0 - 2, 0):y0 + 4, x0:x1 + 1].any(0)),
                    (body[y1 - 4:y1 + 1, x0:x1 + 1].any(0), line[y1 - 3:y1 + 3, x0:x1 + 1].any(0)),
                    (body[y0:y1 + 1, x0:x0 + 5].any(1), line[y0:y1 + 1, max(x0 - 2, 0):x0 + 4].any(1)),
                    (body[y0:y1 + 1, x1 - 4:x1 + 1].any(1), line[y0:y1 + 1, x1 - 3:x1 + 3].any(1))):
        shares.append(has.mean())
        miss += (~has).sum()
        seen += (~has & ln).sum()
    shares.sort()
    # one side may be almost gone when the other three are plainly there
    if shares[0] < .35 and (shares[0] < .06 or shares[1] < .7) or miss < 10 or seen < (.08 if shares[1] > .97 and shares[0] > .2 else .25 if shares[1] > .9 else .7) * miss:
        return fg
    # the rim itself is enough: the inside is worked out from edges later
    out = fg.copy()
    if shares[1] > .9:                                        # specks outside a plain rectangle are not part of it
        out[:max(y0 - 1, 0)] = out[y1 + 2:] = False
        out[:, :max(x0 - 1, 0)] = out[:, x1 + 2:] = False
    out[y0:y0 + 3, x0:x1 + 1] = out[y1 - 2:y1 + 1, x0:x1 + 1] = True
    out[y0:y1 + 1, x0:x0 + 3] = out[y0:y1 + 1, x1 - 2:x1 + 1] = True
    return out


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
            f = fill_holes(l2 == i)
            ys, xs = np.nonzero(f)
            hull = cv2.contourArea(cv2.convexHull(np.c_[xs, ys].astype(np.int32)))
            solid = f.sum() / max(hull, 1)
            even = 1 / (1 + L[l2 == i].std(0).sum() / 10)
            s = f.mean() * (solid > .9) * even * (1.6 if st[i, 4] < .7 * f.sum() else 1)
            if s > score:
                best, score = f, s
                rest = [j for j in range(1, n) if j != i and st[j, 2] * st[j, 3] > .3 * st[i, 2] * st[i, 3]
                        and .5 < st[j, 3] / st[i, 3] < 2 and not (st[j, 0] < 2 and st[j, 0] + st[j, 2] > w - 3)]
                for j in rest:                                # sister units of the same colour
                    best = best | fill_holes(l2 == j)
    return best


def backdrop(L):
    """A screenshot or catalogue page: a plain backdrop picture sits inside plain page margins, and the partition
    runs from its top to its bottom. Returns the crop (x0, y0, x1, y1) that leaves the page out, or None."""
    h, w = L.shape[:2]
    bg = Background(L)
    if not bg.uniform:
        return None
    D = bg.distance(L)
    body = fill_holes(_keep_main(cv2.morphologyEx((D > max(9.0, 3.2 * bg.noise)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0))
    ys, xs = np.nonzero(body.mean(1) > .3)[0], np.nonzero(body.mean(0) > .3)[0]
    if not len(ys) or not len(xs):
        return None
    y0, y1, x0, x1 = ys[0], ys[-1] + 1, xs[0], xs[-1] + 1
    if x1 - x0 < 100 or y1 - y0 < 100:
        return None
    e = int(.07 * (x1 - x0))
    if min(body[y0:y1, x0:x0 + e].mean(), body[y0:y1, x1 - e:x1].mean()) < .98:
        return None
    s = L[y0 + 4:y1 - 4, x0 + 4:x1 - 4]
    q = max(6, int(.06 * s.shape[1]))
    a, b = s[:, :q].reshape(-1, 3), s[:, -q:].reshape(-1, 3)
    ca, cb = np.median(a[::5], 0), np.median(b[::5], 0)
    if np.linalg.norm(ca - cb) > 7 or max(np.percentile(np.linalg.norm(a[::5] - ca, axis=1), 90), np.percentile(np.linalg.norm(b[::5] - cb, axis=1), 90)) > 6:
        return None
    wall = _len(s - np.float32((ca + cb) / 2)) < 8
    col = wall.mean(0)
    side = np.nonzero(col < .8)[0]                            # plain strip on the left and on the right
    if not len(side) or side[0] < .08 * s.shape[1] or s.shape[1] - side[-1] < .08 * s.shape[1]:
        return None
    mid = wall[:, side[0]:side[-1] + 1]
    ends = max(mid[:4].mean(), mid[-4:].mean())
    if ends > .4 or not .02 < mid.mean() < .9:                # the partition must reach both ends and show the wall through
        return None
    return int(x0 + 4), int(y0 + 2), int(x1 - 4), int(y1 - 2)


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
    n, lb, st, _ = cv2.connectedComponentsWithStats(fill_holes(mask).astype(np.uint8), connectivity=8)
    big = 1 + np.nonzero(st[1:, 4] > .25 * st[1:, 4].max())[0] if n > 1 else []
    if len(big) > 1:                                          # several units side by side are not one rectangle
        return None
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
    filled = fill_holes(mask)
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


def sides_on_edges(q, L):
    """Share of each side of the quad that lies on a real edge. A shadow has a soft border and scores low."""
    gr = _gradient(L)
    near = cv2.dilate((gr > max(2.5, 5 * float(np.median(gr[::3, ::3])))).astype(np.uint8), np.ones((5, 5), np.uint8))
    out = []
    for i in range(4):
        p = q[i] + (q[(i + 1) % 4] - q[i]) * np.linspace(.03, .97, 200)[:, None]
        j = np.round(p).astype(int).clip(0, [L.shape[1] - 1, L.shape[0] - 1])
        out.append(float(near[j[:, 1], j[:, 0]].mean()))
    return out


def is_skewed(q, tol=0.006):
    q = order_quad(q)
    s = max(np.ptp(q[:, 0]), np.ptp(q[:, 1]))
    dev = max(abs(q[0, 0] - q[3, 0]), abs(q[1, 0] - q[2, 0]), abs(q[0, 1] - q[1, 1]), abs(q[3, 1] - q[2, 1]))
    return dev / s > tol
