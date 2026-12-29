"""Split the partition into structure, infill panels and openings, with sub-pixel outlines.

The idea: whatever runs around the edge of a region is its frame. Everything inside
the frame is a cell. Each cell is then examined the same way, so a perforated panel
inside a metal frame, or a frame inside a frame, is found by the same rule.
"""
import cv2
import numpy as np
from scipy import ndimage as ndi
from ..imaging.normalize import fill_holes
from . import assembly
from skimage.filters import threshold_otsu
from skimage.measure import find_contours

CLASSES = ("frame", "cnc", "glass", "fluted_glass", "metal_panel", "wood_panel", "stone_panel", "open")


def _dist(L, c):
    # lightness counts a little less than hue, so shading does not split a surface
    d = (L - np.asarray(c, np.float32)) * np.float32([0.85, 1.15, 1.15])
    return np.sqrt(np.einsum("...i,...i->...", d, d))


def _largest_contour(field, off):
    cs = find_contours(np.pad(field, 2, constant_values=0.0), 0.5)
    cs = [c for c in cs if len(c) > 5 and np.allclose(c[0], c[-1])]
    if not cs:
        return None
    area = lambda c: 0.5 * abs(np.dot(c[:-1, 0], c[1:, 1]) - np.dot(c[1:, 0], c[:-1, 1]))
    c = max(cs, key=area)
    # find_contours uses pixel centres; +0.5 moves to pixel-edge coordinates
    return (c[:, ::-1] - 2 + 0.5 + [off[1], off[0]])


def _med(a, axis=None):
    """Median; big arrays are sampled evenly, which changes nothing that matters."""
    k = max(1, len(a) // 20000)
    return np.median(a[::k], axis=axis)


def _local(sub, m, r):
    """Average colour of the pixels in `m`, carried smoothly to the pixels around them."""
    h, w = m.shape
    q = 1 if min(h, w) < 160 else 2                           # the result is smooth: half size is plenty
    M = m[::q, ::q].astype(np.float32)
    S = sub[::q, ::q]
    k = ((r // q) | 1, (r // q) | 1)
    n = cv2.blur(M, k)
    c = cv2.blur(cv2.multiply(S, cv2.merge([M, M, M])), k)
    flat = S[M > 0]
    flat = flat.mean(0) if len(flat) else np.zeros(3, np.float32)
    n3 = cv2.merge([n, n, n])
    out = np.where(n3 > 1e-3, c / np.maximum(n3, 1e-3), flat).astype(np.float32)
    return out if q == 1 else cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)


def outline(L, comp, inside=None, outside=None):
    """Sub-pixel outline of a component: halfway between the colours just inside and just outside.

    Both colours are taken locally, so a lamp, a shadow or a metallic sheen does not move the edge.
    """
    ys, xs = np.nonzero(comp.any(1))[0], np.nonzero(comp.any(0))[0]
    pad = 14
    y0, y1 = max(ys[0] - pad, 0), min(ys[-1] + pad + 1, L.shape[0])
    x0, x1 = max(xs[0] - pad, 0), min(xs[-1] + pad + 1, L.shape[1])
    sub, m = L[y0:y1, x0:x1], comp[y0:y1, x0:x1]
    u = np.pad(m, 1).astype(np.uint8)
    di = cv2.distanceTransform(u, cv2.DIST_L2, 3)[1:-1, 1:-1]
    do = cv2.distanceTransform(1 - m.astype(np.uint8), cv2.DIST_L2, 3) if not m.all() else np.zeros(m.shape, np.float32)
    top = float(di.max())
    ci = _local(sub, (di >= min(2.6, top * .75)) & (di <= 8), 15)
    ring = (do >= 2.6) & (do <= 8)
    f = None
    if ring.any():
        co = _local(sub, ring, 15)
        v = ci - co
        d2 = np.einsum("...i,...i->...", v, v)
        f = np.einsum("...i,...i->...", sub - co, v) / np.maximum(d2, 1e-6)
        f = np.where(d2 > 9, f, (di > 0).astype(np.float32))
    elif outside is not None:
        f = m.astype(np.float32)
    else:
        f = m.astype(np.float32)
    f = np.clip(np.where(di > 2.9, 1.0, np.where((di > 0) | (do <= 2.9), f, 0.0)), 0, 1).astype(np.float32)
    c = _largest_contour(f, (y0, x0))
    if c is not None and len(c):
        a = 0.5 * abs(np.dot(c[:-1, 0], c[1:, 1]) - np.dot(c[1:, 0], c[:-1, 1]))
        fill = fill_holes(m).sum()
        if 0.8 < a / max(fill, 1) < 1.25:
            return c
    return _largest_contour(cv2.GaussianBlur(m.astype(np.float32), (3, 3), 0), (y0, x0))


def _dot(L, comp):
    """A hole only a few pixels wide: its size comes from how much light it adds up to, not from its pixels."""
    ys, xs = np.nonzero(comp)
    y0, y1, x0, x1 = max(ys.min() - 4, 0), ys.max() + 5, max(xs.min() - 4, 0), xs.max() + 5
    s, m = L[y0:y1, x0:x1], comp[y0:y1, x0:x1]
    do = cv2.distanceTransform(1 - m.astype(np.uint8), cv2.DIST_L2, 3)
    ring = (do >= 2) & (do <= 4)
    if not ring.any():
        return None
    co = np.median(s[ring], axis=0)
    d = s - co
    k = np.argmax((d[m] ** 2).sum(1))
    v = d[m][k]
    f = np.clip((d @ v) / max(float(v @ v), 1e-6), 0, 1) * (do < 2)
    a = float(f.sum())
    if a < 2:
        return None
    long = max(np.ptp(xs), np.ptp(ys)) + 1
    if long > 1.7 * (min(np.ptp(xs), np.ptp(ys)) + 1):
        return outline(L, comp)                               # a short slot, not a dot
    yy, xx = np.mgrid[y0:y1, x0:x1]
    cx, cy, r = float((xx * f).sum() / a) + .5, float((yy * f).sum() / a) + .5, np.sqrt(a / np.pi)
    t = np.linspace(0, 2 * np.pi, 33)
    return np.c_[cx + r * np.cos(t), cy + r * np.sin(t)]


def _band(mask, lo, hi):
    d = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    b = (d > lo) & (d <= hi)
    return b if b.any() else d >= d.max() * 0.7


def _biggest(m):
    n, lb, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=4)
    return lb == 1 + int(st[1:, 4].argmax()) if n > 1 else m


def _erode(m, n):
    return cv2.erode(np.pad(m.astype(np.uint8), 1), np.ones((3, 3), np.uint8), iterations=n)[1:-1, 1:-1] > 0


def _rim(m):
    """Pixels of m that touch something outside m."""
    return m & ~_erode(m, 1)


def _by_colour(L, region, band, core, cap):
    px = L[band]
    if len(px) < 40:
        return None
    _, lb, _ = cv2.kmeans(px.astype(np.float32), min(3, len(px)), None, (3, 25, 0.3), 1, cv2.KMEANS_PP_CENTERS)
    c = np.median(px[lb.ravel() == np.bincount(lb.ravel()).argmax()], axis=0)
    D = _dist(L, c)
    v = D[core]
    t = float(np.clip(threshold_otsu(np.clip(v[::max(1, len(v) // 60000)], 0, 90)), 7, cap)) if np.ptp(v) > 1e-3 else 7.0
    f = region & (D < t)
    return _biggest(f) if f.any() else None


def _by_local_colour(L, region, seed, core, cap):
    """Follow the frame colour as it changes along the metal."""
    f = seed
    r = max(15, int(0.05 * max(region.shape)))
    for _ in range(4):
        D = _dist(L, _local(L, _erode(f, 1) if f.sum() > 400 else f, r))
        v = D[core]
        if np.ptp(v) < 1e-3:
            break
        t = float(np.clip(threshold_otsu(np.clip(v[::max(1, len(v) // 60000)], 0, 60)), 6, min(cap, 26)))
        g = region & (D < t)
        if not g.any():
            break
        g = _biggest(g)
        same = (g ^ f).mean() < 1e-4
        f = g
        if same:
            break
    return f


def _by_local_contrast(L, region, noise):
    """Pierced screens: metal and openings alternate everywhere, while the light changes across the panel.
    The dividing level is worked out neighbourhood by neighbourhood, as the middle of the light and dark there."""
    h, w = region.shape
    out, both = [], []
    rim = _band(region, 1.5, 6.0)

    def add(v, clear, t):
        """v > 0 on one side of the dividing level. The metal is the side that runs round the edge."""
        for g in (v, -v):
            f = region & (g > 0)
            if (f & rim).sum() > .6 * rim.sum():
                out.append(_biggest(_close_margin(region, f, clear)))
                both.append((g, clear, t))
                return

    k = max(15, int(.045 * max(h, w))) | 1
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    for ch in (L[..., 0], L[..., 2] * 1.3 + L[..., 1] * .5):
        c = np.where(region, ch, float(_med(ch[region]))).astype(np.float32)
        s = cv2.GaussianBlur(c, (0, 0), 1.0)
        hi, lo = cv2.dilate(s, ker), cv2.erode(s, ker)
        # carry levels from places with both materials to places with only one
        t = float(np.percentile((hi - lo)[region][::7], 75))
        if t < max(9, 6 * noise):
            continue
        wgt = np.clip((hi - lo) / t, 0, 1.5) ** 4 * region
        b = (2 * k | 1, 2 * k | 1)
        n = cv2.blur(cv2.blur(wgt.astype(np.float32), b), b) + 1e-6
        mid = cv2.blur(cv2.blur(((hi + lo) / 2 * wgt).astype(np.float32), b), b) / n
        add(c - mid, (hi - lo) > .5 * t, t)
    if len(both) == 2:                                        # lightness is crisp, colour still tells in the dark: use the two together
        (a, s1, t1), (b, s2, t2) = both
        del out[1]                                            # colour alone is blurred in most photos
        # in deep shade the metal can turn darker than the wall: trust lightness only where it agrees with colour
        agree = cv2.blur(cv2.blur((a * b / (t1 * t2) * region).astype(np.float32), (k, k)), (k, k))
        w = np.clip(agree / max(.4 * float(_med(agree[region])), 1e-6), 0, 1)
        add(2 * w * a / t1 + b / t2, s1, 1)
    return out


def _close_margin(region, f, clear):
    """The plain border round a pierced panel has nothing to compare with, so its level is a guess.
    Its width is read where the pattern is clear, and then holds along the whole side."""
    ys, xs = np.nonzero(region.any(1))[0], np.nonzero(region.any(0))[0]
    y0, y1, x0, x1 = ys[0], ys[-1] + 1, xs[0], xs[-1] + 1
    box = np.s_[y0:y1, x0:x1]
    r, hole, sure = region[box], (region & ~f)[box], (region & clear)[box]
    level = hole.sum() / max(r.sum(), 1)
    if level < .08:
        return f
    fill = np.zeros_like(r)

    def width(h, u, a):
        """First depth (rows of h) where the share of openings is that of the pattern, not of a shadow line."""
        n = max(4, min(int(.2 * h.shape[0]), 220))
        got = []
        for v in (u, a):                                      # where the pattern is clear, and everywhere
            c = v[:n].sum(1)
            m = (h[:n] & v[:n]).sum(1) / np.maximum(c, 1)
            full = np.median(m[n // 3:])
            high = m >= min(max(2.6 * full, .5), .85)         # a thin line is a shadow, a thick one a row of cutouts
            run = ndi.label(high)[0]
            high &= np.bincount(run)[run] < 6
            ok = (c > .1 * h.shape[1]) & (m > .35 * full) & ~high
            got += [i for i in range(2, n - 4) if ok[i:i + 4].all()][:1]
        return min(got, default=0)

    if r.mean() > .97:                                        # rectangular: each side has its own border
        for k in range(4):
            i = width(np.rot90(hole, k), np.rot90(sure, k), np.rot90(r, k))
            np.rot90(fill, k)[:i] = True
    else:
        d = cv2.distanceTransform(np.pad(r.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        top = int(min(.4 * d.max(), 200))
        if top < 6:
            return f
        q = np.minimum(d, top + 1).astype(int)
        m = np.bincount(q[hole & sure], minlength=top + 2)[:top + 1] / np.maximum(np.bincount(q[sure], minlength=top + 2)[:top + 1], 1)
        lv = np.median(m[top // 2:])
        on = [i for i in range(3, top - 3) if (m[i:i + 4] > .5 * lv).all()]
        if on:
            fill = d < on[0] - .5
    out = f.copy()
    out[box] |= fill & r
    return out


def _by_edges(region, grad, noise, band):
    """Everything reachable from the outline without crossing an edge is one surface."""
    low = region & (grad < np.clip(3.0 * noise, 0.8, 3.0))
    n, lb, st, _ = cv2.connectedComponentsWithStats(low.astype(np.uint8), connectivity=4)
    if n < 2:
        return None
    ok = st[:, 4] >= 12
    ok[0] = False
    low = ok[lb]
    if not low.any():
        return None
    # blurred edge pixels go to the nearest surface
    _, near = cv2.distanceTransformWithLabels((~low).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    to = np.zeros(near.max() + 1, np.int32)
    to[near[low]] = lb[low]
    full = np.where(region, to[near], 0)
    k = np.bincount(full[band], minlength=n)
    k[0] = 0
    rim = np.nonzero(k > 0.03 * band.sum())[0]
    return _biggest(np.isin(full, rim)) if len(rim) else None


def _fit(frame, region, core, edge, near_edge, power):
    """How well a frame proposal agrees with the edges in the picture (0..1), judged neighbourhood by
    neighbourhood: a proposal that is right in the light and wrong in the dark must not win."""
    if frame is None:
        return 0.0, None
    rest = region & ~frame & core
    if rest.sum() < 25:
        return 0.0, None
    b = _rim(frame) & core
    if not b.any():
        return 0.0, None
    h, w = region.shape
    t = max(24, int(np.sqrt(h * w) / 9))
    ny, nx = -(-h // t), -(-w // t)
    cell = (np.arange(h) // t)[:, None] * nx + (np.arange(w) // t)[None]
    tot = lambda m, v=None: np.bincount(cell[m], weights=None if v is None else v[m], minlength=ny * nx).astype(float)
    inner = _erode(frame, 2)
    B, on = tot(b), tot(b & near_edge)
    E, miss = tot(edge & core, power), tot(edge & inner, power)
    # edges deep inside a cell are that cell's own pattern (a pierced panel in a frame): they count little
    own = tot(edge & core & _erode(region & ~frame, 4), power)
    s = np.where(B > 0, on / np.maximum(B, 1), 0.0) * (1 - np.minimum(1, 1.5 * miss / np.maximum(E, 1e-6)))
    wgt = np.maximum(tot(edge & core) * (1 - own / np.maximum(E, 1e-6)), B)
    if wgt.sum() < 1:
        return 0.0, None
    return float((s * wgt).sum() / wgt.sum()) - .1 * float(own.sum() / max(E.sum(), 1e-6)), rest


def _split(L, region, grad, see=None, cap=45, step_in=0.0):
    """Frame/cell split of one region. None when the region is a single surface."""
    core = _erode(region, 3)
    gc = grad[core]
    if len(gc) < 40:
        return None
    # in a dense pattern half the pixels are edges, so noise is read from the calmest ones
    noise = float(min(_med(gc), 2.2 * np.percentile(gc[::max(1, len(gc) // 20000)], 20)))
    sharp = max(3.5 * noise, 1.1)
    if (gc > sharp).sum() < 25:                               # plain surface: nothing to look for
        return None
    band = _band(region, 2.2, 6.0)
    # centre line of each edge: a blurred edge is wide, but it still has one crest
    # what counts as an edge depends on the contrast nearby: strong in the light, faint in the dark
    k = max(21, int(.06 * max(region.shape))) | 1
    peak = cv2.blur(cv2.dilate(cv2.blur(grad, (3, 3)), np.ones((k, k), np.uint8)), (k, k))
    floor = max(2.5 * noise, .6)
    level = np.maximum(floor, .22 * peak)
    edge = (grad > level) & (grad >= .97 * cv2.dilate(grad, np.ones((5, 5), np.uint8)))
    near_edge = cv2.dilate(edge.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    power = np.clip(grad / level - 1, 0.05, 2)
    best, frame = 0.0, None

    def propose(f, bonus=0.0):
        """bonus: head start for a method that is known to suit this kind of pattern"""
        nonlocal best, frame
        if f is None or not f.any():
            return 0.0
        share = (f & band).sum() / band.sum()
        s, rest = _fit(f, region, core, edge, near_edge, power)
        s = 0.0 if rest is None or share < .5 else s * (.7 + .3 * share)
        if s and cv2.connectedComponents((region & ~f).astype(np.uint8), connectivity=4)[0] > 40:
            # among many cutouts, one that holds edges of its own is a patch of pattern swallowed whole
            own = (edge & core & _erode(region & ~f, 4)).sum() / max((edge & core).sum(), 1)
            s += bonus - 2 * min(own, .2)
        if s > best + 0.004:
            best, frame = s, f
        return s

    c = _by_colour(L, region, band, core, cap)
    propose(c)
    if see is not None:
        f = see & region
        if (region & ~f).sum() > 0.03 * region.sum():
            # only when one material makes up the solid; otherwise the colour split says more
            propose(_biggest(f))
    if best < .97:
        e = _by_edges(region, grad, noise, band)
        propose(e)
        if (edge & core).sum() > .02 * core.sum():            # lots of edges: a pierced pattern
            for f in _by_local_contrast(L, region, noise):
                propose(f, .04)
        seed = e if e is not None and (e & band).sum() > .3 * band.sum() else c
        if best < .97 and seed is not None:
            propose(_by_local_colour(L, region, seed, core, cap))
    if frame is None or best < .55:
        return None
    # soft or faint differences are reflections, not openings
    rest = region & ~frame & core
    a, b = _med(L[_erode(frame, 1) if frame.sum() > 400 else frame], 0), _med(L[rest], 0)
    step = grad[_rim(frame) & core]
    diff = float(np.linalg.norm(a - b))
    # `step_in` is the contrast between this area and the frame around it: ripples from compression
    # or a reflection reach a small part of that, a real inner part much more
    if _med(step) < sharp and diff < 14 or diff < max(8, .22 * step_in):
        return None
    # patches without a real edge around them belong to the frame (glare, shadow, stains)
    n, lb, st, _ = cv2.connectedComponentsWithStats((region & ~frame).astype(np.uint8), connectivity=4)
    if n > 1:
        ring = _rim(region & ~frame) & core
        tot = np.bincount(lb[ring], minlength=n)
        wide = cv2.dilate(edge.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        hit = np.bincount(lb[ring & wide], minlength=n)
        soft = (tot > 0) & (hit < .6 * tot)
        soft[0] = False
        if soft.any():
            frame = frame | soft[lb]
            if (region & ~frame & core).sum() < 25:
                return None
    if n > 40:
        frame = _repeat(region, frame, near_edge)
    frame = _recover_rim(region, frame, grad, noise)
    if (region & ~frame & core).sum() < 25:
        return None
    return a, frame, core


def _extent(d):
    """Where the pattern starts and ends along one direction. Specks out in the solid border do not count."""
    lb, n = ndi.label(d > .3 * np.median(d))
    runs = [(s.start, s.stop) for s, in ndi.find_objects(lb)]
    if not runs:
        return 0, 0
    thin = lambda r: r[1] - r[0] < max(6, .012 * len(d))
    for end in (0, -1):
        while len(runs) > 1:
            gaps = [y[0] - x[1] for x, y in zip(runs, runs[1:])]
            inner = max(gaps[1:] if end == 0 else gaps[:-1], default=0)
            edge = runs[end][0] < 6 or runs[end][1] > len(d) - 6
            if not (edge or thin(runs[end]) and gaps[end] > max(1.3 * inner, 3)):
                break
            runs.pop(end)
    return runs[0][0], runs[-1][1]


def _repeat(region, frame, near_edge):
    """Most pierced screens repeat one motif. Where a spot differs from nearly all of its repeats, it is a
    reflection or deep shade, and the repeats are right."""
    ys, xs = np.nonzero(region.any(1))[0], np.nonzero(region.any(0))[0]
    H = (region & ~frame)[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1].astype(np.float32)
    rows, cols = H.mean(1), H.mean(0)
    a, b = _extent(rows)                                      # the pierced area
    p, q = _extent(cols)
    if b - a < 80 or q - p < 80:
        return frame
    h = H[a:b, p:q]
    m, n = h.shape
    size = cv2.getOptimalDFTSize(2 * m), cv2.getOptimalDFTSize(2 * n)
    F = lambda x: np.fft.rfft2(x, size)
    f1, f0, f2 = F(h), F(np.ones_like(h)), F(h * h)
    back = lambda x: np.fft.irfft2(x, size)
    cnt = np.maximum(back(f0 * f0.conj()), 1)
    # correlation of the pattern with itself, shifted; judged on the overlap only
    xy, sa, sb = back(f1 * f1.conj()) / cnt, back(f1 * f0.conj()) / cnt, back(f0 * f1.conj()) / cnt
    ca, cb = back(f2 * f0.conj()) / cnt, back(f0 * f2.conj()) / cnt
    C = (xy - sa * sb) / np.sqrt(np.maximum((ca - sa ** 2) * (cb - sb ** 2), 1e-4))
    C = np.where(cnt > .3 * m * n, C, 0)
    C = np.fft.fftshift(C).astype(np.float32)
    cy, cx = size[0] // 2, size[1] // 2
    top = (C >= cv2.dilate(C, np.ones((9, 9), np.uint8))) & (C > .72)
    yy, xx = np.nonzero(top)
    v = np.c_[yy - cy, xx - cx]
    d = np.hypot(*v.T)
    v, s = v[d > 10], C[yy, xx][d > 10]
    if len(v) < 4:
        return frame
    v = v[np.argsort(-s)][:24]
    vote, seen = np.zeros_like(h), np.zeros_like(h)
    for dy, dx in v:
        t = np.s_[max(dy, 0):m + min(dy, 0), max(dx, 0):n + min(dx, 0)]
        o = np.s_[max(-dy, 0):m + min(-dy, 0), max(-dx, 0):n + min(-dx, 0)]
        vote[t] += h[o]
        seen[t] += 1
    share = vote / np.maximum(seen, 1)
    want = np.where((seen >= 4) & (share > .7), 1, np.where((seen >= 4) & (share < .3), 0, h))
    k, lb = cv2.connectedComponents((want != h).astype(np.uint8), connectivity=4)
    if k < 2:
        return frame
    core = cv2.erode((want != h).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    real = np.zeros(k, bool)
    real[np.unique(lb[core])] = True                          # not the one-pixel wobble of an edge
    real[0] = False
    # the corrected outline must have something to show for it in the picture, however faint
    rim = lambda x: (x > 0) & (cv2.erode((x > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) == 0)
    old = cv2.dilate(rim(h).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    fresh = rim(want) & ~old
    near = cv2.dilate((lb * real[lb]).astype(np.float32), np.ones((3, 3), np.uint8)).astype(int)
    seenby = near_edge[ys[0] + a:ys[0] + b, xs[0] + p:xs[0] + q]
    tot, hit = np.bincount(near[fresh], minlength=k), np.bincount(near[fresh & seenby], minlength=k)
    real &= hit >= .35 * tot
    fix = real[lb]
    if fix.mean() > .15:                                      # not the same motif after all
        return frame
    new = np.where(fix, want, h) > 0
    out = frame.copy()
    win = np.s_[ys[0] + a:ys[0] + b, xs[0] + p:xs[0] + q]
    out[win] = np.where(region[win], ~new, frame[win])
    return out


def _recover_rim(region, frame, grad, noise):
    """An opening can never reach the outline of the part. Where one seems to, the metal there has the
    colour of the wall behind it: use the faintest lines to tell the two apart."""
    rest = region & ~frame
    n, lb, st, _ = cv2.connectedComponentsWithStats(rest.astype(np.uint8), connectivity=4)
    shell = region & ~_erode(region, 4)
    touch = np.bincount(lb[shell], minlength=n)
    for i in np.nonzero(touch > 12)[0]:
        if i == 0:
            continue
        x, y, w, h, a = st[i]
        win = np.s_[y:y + h, x:x + w]
        c, g, sh = lb[win] == i, grad[win], shell[win]
        best = None
        for t in (max(.35, 1.2 * noise), max(.5, 1.7 * noise), max(.7, 2.3 * noise), max(1.0, 3 * noise)):
            low = c & (g < t)
            k, l2, s2, _ = cv2.connectedComponentsWithStats(low.astype(np.uint8), connectivity=4)
            ok = s2[:, 4] >= 60
            ok[0] = False
            low = ok[l2]
            if not low.any():
                continue
            _, near = cv2.distanceTransformWithLabels((~low).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
            to = np.zeros(near.max() + 1, np.int32)
            to[near[low]] = l2[low]
            full = np.where(c, to[near], 0)
            on = np.bincount(full[sh & c], minlength=k) > 6
            on[0] = False
            rim = on[full] & c
            share = rim.sum() / a
            inner = np.bincount(full[c & ~rim], minlength=k)
            big = inner[inner > 60]
            if share < .75 and len(big):                      # prefer few, clean openings
                q = share + .02 * len(big)
                if best is None or q < best[0]:
                    best = (q, rim)
        if best is not None:
            frame = frame.copy()
            frame[win] |= best[1]
        elif touch[i] > .5 * a:                               # just a thin strip along the outline
            frame = frame.copy()
            frame[win] |= c
    return frame


def _surface(L, comp):
    b = _band(comp, 2.0, 1e9)
    v = L[b]
    v = v[::max(1, len(v) // 20000)]
    m = np.median(v, axis=0)
    return m, np.percentile(np.abs(v[:, 0] - m[0]), 75)


def _fluted(L, comp):
    ys, xs = np.nonzero(comp)
    y0, y1, x0, x1 = ys.min() + 6, ys.max() - 6, xs.min() + 6, xs.max() - 6
    if y1 - y0 < 40 or x1 - x0 < 24:
        return 0.0
    s, m = L[y0:y1, x0:x1, 0], comp[y0:y1, x0:x1]
    if m.mean() < .97:                                        # not a rectangle: average each column over its own part
        m = cv2.erode(comp.astype(np.uint8), np.ones((9, 9), np.uint8))[y0:y1, x0:x1].astype(np.float32)
        k = (max(9, (x1 - x0) // 6) | 1, 1)
        hp = (s - cv2.blur(s * m, k) / np.maximum(cv2.blur(m, k), 1e-3)) * m
        c = m.sum(0)
        s = (hp.sum(0) / np.maximum(c, 1) * (c > 20))[None]
    r = s.mean(0)
    r = r - ndi.uniform_filter1d(r, max(9, len(r) // 6))
    if r.std() < 0.2:
        return 0.0
    f = np.abs(np.fft.rfft(r * np.hanning(len(r)))) ** 2
    k = int(f[4:].argmax()) + 4
    v = float(f[max(0, k - 2):k + 3].sum() / f[2:].sum())
    return v if r.std() > .7 or v > .6 else 0.0


def leaf_class(L, comp, bgdist, bg_uniform, frame_col, solidity):
    """What fills this cell? Returns class, confidence, reason."""
    med, spread = _surface(L, comp)
    d = float(_med(bgdist[_band(comp, 2.0, 1e9)]))
    l, a, b = [float(x) for x in med]
    chroma, hue = float(np.hypot(a, b)), float(np.degrees(np.arctan2(b, a)) % 360)
    if chroma > 9 and _fluted(L, comp) > .3 and _fluted(L.transpose(1, 0, 2), comp.T) > .3:
        return "wood_panel", .92, "woven texture, such as cane", med
    if d < 12 and _fluted(L, comp) > .55:
        return "fluted_glass", .92, "regular vertical ribs", med
    if bg_uniform and d < 7.5:
        return "open", float(np.clip(1 - d / 15, .5, .98)), "same colour as the wall behind", med
    if _fluted(L, comp) > 0.45:
        return "fluted_glass", .7, "regular vertical ribs", med
    if not bg_uniform:
        return "glass", .4, "background shows through; could also be an opening", med
    cool = 130 < hue < 290
    if l > 45 and (cool or chroma < 9) and chroma < 26 and d < 48:
        return "glass", .85 if cool and chroma > 3 else .6, "light tint over the background", med
    if 35 < hue < 95 and chroma > 14:
        return "wood_panel", .55, "warm wood-like colour", med
    return "metal_panel", .55, "opaque flat colour", med


def segment(L, fg, bg, min_px=30, strict=False):
    """List of nodes. Structure nodes own `holes`; every node has a sub-pixel outline in px."""
    g = cv2.GaussianBlur(L, (0, 0), 0.8)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, scale=.125)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, scale=.125)
    grad = np.sqrt(np.einsum("...i,...i->...", gx, gx) + np.einsum("...i,...i->...", gy, gy))
    bgdist = bg.distance(L)
    if not bg.uniform:
        min_px = max(min_px, 160)             # texture specks in a busy photo are not cutouts
    nodes = []

    def add(**k):
        k["id"] = f"r{len(nodes) + 1}"
        nodes.append(k)
        return k

    def visit(comp, off, parent, depth, step_in=0.0, dense=False):
        """comp: small mask whose top-left pixel is at off=(y, x) in the picture."""
        y, x = off
        h, w = comp.shape
        # work in a window with a margin, never on the whole picture
        q = 16
        Y0, X0, Y1, X1 = max(y - q, 0), max(x - q, 0), min(y + h + q, L.shape[0]), min(x + w + q, L.shape[1])
        win = np.s_[Y0:Y1, X0:X1]
        region = np.zeros((Y1 - Y0, X1 - X0), bool)
        region[y - Y0:y - Y0 + h, x - X0:x - X0 + w] = comp
        l = L[win]
        if parent and comp.sum() < 90:
            out = _dot(l, region)
        else:
            out = outline(l, region)
        if out is None:
            return
        out = out + [X0, Y0]
        if depth == 0 and bg.uniform and comp.sum() > 15000 and comp.mean() > .5 and not strict and max(comp.shape[0] / L.shape[0], comp.shape[1] / L.shape[1]) < .99:
            a = assembly.slabs(l, region, bgdist[win], bg.noise, _med(bg.surface()[win].reshape(-1, 3), 0))
            if a:
                framed(a, l, region, out, (Y0, X0), win)
                return
        # a tiny plain cutout needs no further search
        res = _split(l, region, grad[win], fg[win] if bg.uniform else None, 24 if strict else 45, step_in) if depth < 4 and comp.sum() > 400 and not dense else None
        if res is None:
            hull = cv2.contourArea(cv2.convexHull(out.astype(np.float32)))
            cls, conf, why, med = leaf_class(l, region, bgdist[win], bg.uniform, None, comp.sum() / max(hull, 1))
            if comp.sum() < 90 and conf < .6 and parent and not dense and bg.uniform:   # a smudge, not a part
                return
            add(kind="cell", cls=cls, confidence=conf, reason=why, lab=med, outline=out, parent=parent, area=int(comp.sum()))
            return
        col, frame, core = res
        node = add(kind="structure", cls="auto", confidence=.8, reason="", lab=col, outline=out, parent=parent, area=int(frame.sum()))
        two = assembly.two_metals(l, region, frame, bgdist[win]) if depth == 0 and bg.uniform else None
        if two:
            node["parts"] = [dict(outline=(o + [X0, Y0]), lab=_med(l[m], 0), rod=rod) for rod, ms in enumerate(two) for m in ms if (o := outline(l, m)) is not None]
        n, lb, st, _ = cv2.connectedComponentsWithStats((region & ~frame).astype(np.uint8), connectivity=4)
        deep = np.bincount(lb[core], minlength=n)
        many = n > 60 and bg.uniform                          # perforated sheet: even very small holes count
        least = 7 if many else min_px
        size = np.median(st[1:, 4]) if n > 12 else 0
        if n > 12:                                            # how far in from the outline the real cutouts start
            deepness = cv2.distanceTransform(np.pad(region, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
            first = ndi.minimum(deepness, lb, np.arange(1, n))
            start = float(np.percentile(first[st[1:, 4] > .5 * size], 5)) if (st[1:, 4] > .5 * size).any() else 0
        for i in range(1, n):
            sx, sy, sw, sh, sa = st[i]
            if sa < least or deep[i] < .25 * sa:              # edge blur
                continue
            c = lb[sy:sy + sh, sx:sx + sw] == i
            if n > 12 and sa < .3 * size and first[i - 1] < .6 * start:
                continue
            if n > 12 and max(sw, sh) > 9 and sa < .7 * size:  # light catching the frame's inner edge
                thick = float(cv2.distanceTransform(np.pad(c, 1).astype(np.uint8), cv2.DIST_L2, 3).max())
                if max(sw, sh) > 5 * thick and (thick < 1.7 or thick < 2.7 and sa < .3 * size):
                    continue
            mid = _erode(c, 2)
            jump = float(np.linalg.norm(_med(l[sy:sy + sh, sx:sx + sw][mid if mid.any() else c], 0) - col))
            visit(fill_holes(c) if depth == 0 and sa > 60 * min_px else c, (Y0 + sy, X0 + sx), node["id"], depth + 1, jump, many or n > 12 and sa < .03 * region.sum())

    def framed(a, l, region, out, at, win):
        """Outer frame, slabs, and the lattice or bars between them."""
        Y0, X0 = at
        shift = lambda o: o + [X0, Y0]
        y0, y1, x0, x1 = a["box"]
        inner = np.zeros(region.shape, bool)
        inner[y0:y1, x0:x1] = True
        top = add(kind="structure", cls="frame", confidence=.85, reason="straight outer frame", lab=_med(l[_erode(region & ~inner, 2)], 0),
                  outline=out, parent=None, area=int((region & ~inner).sum()))
        ry, rx = np.nonzero(region.mean(1) > .3)[0], np.nonzero(region.mean(0) > .3)[0]
        if region[ry[0]:ry[-1] + 1, rx[0]:rx[-1] + 1].mean() > .96 and len(ry) > .985 * np.ptp(np.nonzero(region.any(1))[0]) and len(rx) > .97 * np.ptp(np.nonzero(region.any(0))[0]):      # a plain rectangle: worn edges are light, not shape
            e = [rx[0], ry[0], rx[-1] + 1, ry[-1] + 1]
            top["outline"] = shift(np.array([[e[0], e[1]], [e[2], e[1]], [e[2], e[3]], [e[0], e[3]], [e[0], e[1]]], float))
        solid = np.any(a["slabs"], axis=0)
        for m in a["slabs"]:
            o = outline(l, m)
            if o is None:
                continue
            o = _snap(o, a["box"])
            med, _ = _surface(l, m)
            add(kind="cell", cls="stone_panel", confidence=.7, reason="large solid slab in the frame", lab=med, outline=shift(o), parent=top["id"], area=int(m.sum()))
        n, lb, st, _ = cv2.connectedComponentsWithStats((inner & ~solid).astype(np.uint8), connectivity=4)
        for i in range(1, n):
            if st[i, 4] < .02 * inner.sum():
                continue
            z = lb == i
            o = _largest_contour(cv2.GaussianBlur(z.astype(np.float32), (3, 3), 0), (0, 0))
            metal = z & ~a["see"]
            mid = add(kind="structure", cls="auto", confidence=.75, reason="open part between the slabs", lab=_med(l[metal], 0), outline=shift(_snap(o, a["box"])),
                      parent=top["id"], area=int(metal.sum()))
            k, l2, s2, _ = cv2.connectedComponentsWithStats((a["see"] & z).astype(np.uint8), connectivity=4)
            for j in range(1, k):
                sx, sy, sw, sh, sa = s2[j]
                if sa < min_px:
                    continue
                q = np.s_[max(sy - 16, 0):sy + sh + 16, max(sx - 16, 0):sx + sw + 16]
                c = outline(l[q], l2[q] == j)
                if c is not None:
                    med, _ = _surface(l[q], l2[q] == j)
                    add(kind="cell", cls="open", confidence=.9, reason="the wall shows through", lab=med, parent=mid["id"], area=int(sa),
                        outline=shift(_snap(c + [q[1].start, q[0].start], a["box"])))

    filled = fill_holes(fg)
    n, lb, st, _ = cv2.connectedComponentsWithStats(filled.astype(np.uint8), connectivity=4)
    for i in sorted(range(1, n), key=lambda i: (st[i, 0], st[i, 1])):
        sx, sy, sw, sh, sa = st[i]
        if sa >= 6 * min_px:
            visit(lb[sy:sy + sh, sx:sx + sw] == i, (sy, sx), None, 0)
    nodes[:] = _drop_wall(nodes, L.shape)
    _agree(nodes, bg)
    return nodes


def _snap(o, box, near=3.5):
    """Edges that run along the frame lie exactly on it."""
    y0, y1, x0, x1 = box
    o = o.copy()
    for a, e in ((0, x0), (0, x1), (1, y0), (1, y1)):
        o[np.abs(o[:, a] - e) < near, a] = e
    return o


def _drop_wall(nodes, shape):
    """A border that runs off the picture on opposite sides and holds one big panel is the wall behind it."""
    h, w = shape[:2]
    for p in [d for d in nodes if d["parent"] is None and d["kind"] == "structure"]:
        lo, hi = p["outline"].min(0), p["outline"].max(0)
        off = [lo[0] < 4, hi[0] > w - 4, lo[1] < 4, hi[1] > h - 4]
        if not (off[0] and off[1] or off[2] and off[3]):
            continue
        area = lambda d: abs(cv2.contourArea(d["outline"].astype(np.float32)))
        kids = sorted([d for d in nodes if d["parent"] == p["id"]], key=area, reverse=True)
        if kids and kids[0]["kind"] == "structure" and area(kids[0]) > .3 * area(p) and (len(kids) == 1 or area(kids[1]) < .1 * area(kids[0])):
            gone = {p["id"]} | {d["id"] for d in kids[1:]}
            kids[0]["parent"] = None
            nodes = [d for d in nodes if d["id"] not in gone and d["parent"] not in gone]
    return nodes


def _agree(nodes, bg):
    """Openings lit differently are still openings: settle doubtful cells by their hue and their neighbours."""
    for p in [d for d in nodes if d["kind"] == "structure"]:
        kids = [d for d in nodes if d["parent"] == p["id"] and d["kind"] == "cell"]
        full = abs(cv2.contourArea(p["outline"].astype(np.float32)))
        small = [d for d in kids if d["area"] < .03 * full]
        if len(small) >= 10:                                  # a pattern of many small holes is pierced, whatever shows through
            c = np.median([d["lab"] for d in small], axis=0)
            for d in small:
                if np.linalg.norm(d["lab"] - p["lab"]) > .35 * np.linalg.norm(c - p["lab"]):
                    d.update(cls="open", confidence=.9, reason="one of many openings in a pattern")
    cells = [d for d in nodes if d["kind"] == "cell"]
    sure = [d for d in cells if d["confidence"] >= .8 or d["cls"] == "open"]
    for d in cells:
        if d["cls"] in ("fluted_glass", "stone_panel") or d["confidence"] >= .9:
            continue
        like = [c for c in sure if c is not d and np.linalg.norm(c["lab"][1:] - d["lab"][1:]) < 3.2 and abs(c["lab"][0] - d["lab"][0]) < 16]
        if len(like) >= 2:
            k = max({c["cls"] for c in like}, key=lambda t: sum(c["cls"] == t for c in like))
            if k != d["cls"] and sum(c["cls"] == k for c in like) > .6 * len(like):
                d.update(cls=k, reason="same as similar areas nearby", confidence=.75)
