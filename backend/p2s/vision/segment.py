"""Split the partition into structure, infill panels and openings, with sub-pixel outlines.

The idea: whatever runs around the edge of a region is its frame. Everything inside
the frame is a cell. Each cell is then examined the same way, so a perforated panel
inside a metal frame, or a frame inside a frame, is found by the same rule.
"""
import cv2
import numpy as np
from scipy import ndimage as ndi
from ..imaging.normalize import fill_holes
from skimage.filters import threshold_otsu
from skimage.measure import find_contours

CLASSES = ("frame", "cnc", "glass", "fluted_glass", "metal_panel", "wood_panel", "open")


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
    """How well a frame proposal agrees with the edges in the picture (0..1)."""
    if frame is None:
        return 0.0, None
    rest = region & ~frame & core
    if rest.sum() < 25:
        return 0.0, None
    b = _rim(frame) & core
    if not b.any():
        return 0.0, None
    on = near_edge[b].mean()                                  # its borders lie on edges
    inner = _erode(frame, 3)
    miss = power[edge & inner].sum() / max(power[edge & core].sum(), 1e-6)     # strong edges it runs straight across
    return float(on * (1 - min(1, 1.5 * miss))), rest


def _split(L, region, grad, see=None, cap=45, step_in=0.0):
    """Frame/cell split of one region. None when the region is a single surface."""
    core = _erode(region, 3)
    gc = grad[core]
    if len(gc) < 40:
        return None
    noise = float(_med(gc))
    sharp = max(3.5 * noise, 1.1)
    if (gc > sharp).sum() < 25:                               # plain surface: nothing to look for
        return None
    band = _band(region, 2.2, 6.0)
    # centre line of each edge: a blurred edge is wide, but it still has one crest
    edge = (grad > sharp) & (grad >= .97 * cv2.dilate(grad, np.ones((5, 5), np.uint8)))
    near_edge = cv2.dilate(edge.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    power = grad - sharp
    best, frame = 0.0, None

    def propose(f, bonus=0.0):
        nonlocal best, frame
        if f is None or not f.any():
            return 0.0
        share = (f & band).sum() / band.sum()
        s, rest = _fit(f, region, core, edge, near_edge, power)
        s = 0.0 if rest is None or share < .5 else s * (.7 + .3 * share)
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
        wide = cv2.dilate(edge.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
        hit = np.bincount(lb[ring & wide], minlength=n)
        soft = (tot > 0) & (hit < .6 * tot)
        soft[0] = False
        if soft.any():
            frame = frame | soft[lb]
            if (region & ~frame & core).sum() < 25:
                return None
    frame = _recover_rim(region, frame, grad, noise)
    if (region & ~frame & core).sum() < 25:
        return None
    return a, frame, core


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
    if y1 - y0 < 40 or x1 - x0 < 40 or comp[y0:y1, x0:x1].mean() < .97:
        return 0.0
    s = L[y0:y1, x0:x1, 0]
    r = s.mean(0)
    r = r - ndi.uniform_filter1d(r, max(9, len(r) // 6))
    if r.std() < 0.7:
        return 0.0
    f = np.abs(np.fft.rfft(r * np.hanning(len(r)))) ** 2
    k = int(f[4:].argmax()) + 4
    return float(f[max(0, k - 2):k + 3].sum() / f[2:].sum())


def leaf_class(L, comp, bgdist, bg_uniform, frame_col, solidity):
    """What fills this cell? Returns class, confidence, reason."""
    med, spread = _surface(L, comp)
    d = float(_med(bgdist[_band(comp, 2.0, 1e9)]))
    l, a, b = [float(x) for x in med]
    chroma, hue = float(np.hypot(a, b)), float(np.degrees(np.arctan2(b, a)) % 360)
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

    def visit(comp, off, parent, depth, step_in=0.0):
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
        out = outline(l, region)
        if out is None:
            return
        out = out + [X0, Y0]
        # a tiny plain cutout needs no further search
        res = _split(l, region, grad[win], fg[win] if bg.uniform else None, 24 if strict else 45, step_in) if depth < 4 and comp.sum() > 400 else None
        if res is None:
            hull = cv2.contourArea(cv2.convexHull(out.astype(np.float32)))
            cls, conf, why, med = leaf_class(l, region, bgdist[win], bg.uniform, None, comp.sum() / max(hull, 1))
            if comp.sum() < 90 and conf < .6 and parent and bg.uniform:   # a smudge, not a part
                return
            add(kind="cell", cls=cls, confidence=conf, reason=why, lab=med, outline=out, parent=parent, area=int(comp.sum()))
            return
        col, frame, core = res
        node = add(kind="structure", cls="auto", confidence=.8, reason="", lab=col, outline=out, parent=parent, area=int(frame.sum()))
        n, lb, st, _ = cv2.connectedComponentsWithStats((region & ~frame).astype(np.uint8), connectivity=4)
        deep = np.bincount(lb[core], minlength=n)
        for i in range(1, n):
            sx, sy, sw, sh, sa = st[i]
            if sa < min_px or deep[i] < .25 * sa:             # edge blur
                continue
            c = lb[sy:sy + sh, sx:sx + sw] == i
            m = lb == i
            mid = _erode(m, 2)
            jump = float(np.linalg.norm(_med(l[mid if mid.any() else m], 0) - col))
            visit(fill_holes(c) if depth == 0 and sa > 60 * min_px else c, (Y0 + sy, X0 + sx), node["id"], depth + 1, jump)

    filled = fill_holes(fg)
    n, lb, st, _ = cv2.connectedComponentsWithStats(filled.astype(np.uint8), connectivity=4)
    for i in sorted(range(1, n), key=lambda i: (st[i, 0], st[i, 1])):
        sx, sy, sw, sh, sa = st[i]
        if sa >= 6 * min_px:
            visit(lb[sy:sy + sh, sx:sx + sw] == i, (sy, sx), None, 0)
    _agree(nodes, bg)
    return nodes


def _agree(nodes, bg):
    """Openings lit differently are still openings: settle doubtful cells by their hue and their neighbours."""
    cells = [d for d in nodes if d["kind"] == "cell"]
    sure = [d for d in cells if d["confidence"] >= .8 or d["cls"] == "open"]
    for d in cells:
        if d["cls"] in ("fluted_glass",) or d["confidence"] >= .9:
            continue
        like = [c for c in sure if c is not d and np.linalg.norm(c["lab"][1:] - d["lab"][1:]) < 3.2 and abs(c["lab"][0] - d["lab"][0]) < 16]
        if len(like) >= 2:
            k = max({c["cls"] for c in like}, key=lambda t: sum(c["cls"] == t for c in like))
            if k != d["cls"] and sum(c["cls"] == k for c in like) > .6 * len(like):
                d.update(cls=k, reason="same as similar areas nearby", confidence=.75)
