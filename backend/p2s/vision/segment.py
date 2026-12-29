"""Split the partition into structure, infill panels and openings, with sub-pixel outlines.

The idea: whatever runs around the edge of a region is its frame. Everything inside
the frame is a cell. Each cell is then examined the same way, so a perforated panel
inside a metal frame, or a frame inside a frame, is found by the same rule.
"""
import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.measure import find_contours

CLASSES = ("frame", "cnc", "glass", "fluted_glass", "metal_panel", "wood_panel", "open")


def _dist(L, c):
    # lightness counts a little less than hue, so shading does not split a surface
    d = L - np.asarray(c, np.float32)
    return np.sqrt((0.85 * d[..., 0]) ** 2 + (1.15 * d[..., 1]) ** 2 + (1.15 * d[..., 2]) ** 2)


def _largest_contour(field, off):
    cs = find_contours(np.pad(field, 2, constant_values=0.0), 0.5)
    cs = [c for c in cs if len(c) > 5 and np.allclose(c[0], c[-1])]
    if not cs:
        return None
    area = lambda c: 0.5 * abs(np.dot(c[:-1, 0], c[1:, 1]) - np.dot(c[1:, 0], c[:-1, 1]))
    c = max(cs, key=area)
    # find_contours uses pixel centres; +0.5 moves to pixel-edge coordinates
    return (c[:, ::-1] - 2 + 0.5 + [off[1], off[0]])


def outline(L, comp, inside, outside):
    """Sub-pixel outline of component `comp` halfway between two colours."""
    ys, xs = np.nonzero(comp)
    pad = 5
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, L.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, L.shape[1])
    sub, m = L[y0:y1, x0:x1], comp[y0:y1, x0:x1]
    v = np.asarray(inside, np.float32) - np.asarray(outside, np.float32)
    f = ((sub - outside) @ v) / max(float(v @ v), 1e-6)
    core = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    near = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    f = np.clip(np.where(core, 1.0, np.where(near, f, 0.0)), 0, 1).astype(np.float32)
    c = _largest_contour(f, (y0, x0))
    # a badly behaved colour field (textured surroundings) falls back to the mask itself
    if c is not None and len(c):
        a = 0.5 * abs(np.dot(c[:-1, 0], c[1:, 1]) - np.dot(c[1:, 0], c[:-1, 1]))
        fill = ndi.binary_fill_holes(m).sum()
        if 0.75 < a / max(fill, 1) < 1.35:
            return c
    return _largest_contour(cv2.GaussianBlur(m.astype(np.float32), (3, 3), 0), (y0, x0))


def _band(mask, lo, hi):
    d = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    b = (d > lo) & (d <= hi)
    return b if b.any() else d >= d.max() * 0.7


def _split_by_background(L, region, solid):
    """Several materials share the outline: use the see-through holes themselves."""
    if solid is None:
        return None
    frame = solid & region
    if (region & ~frame).sum() < 0.05 * region.sum():
        return None
    core = cv2.erode(np.pad(region.astype(np.uint8), 1), np.ones((3, 3), np.uint8), iterations=3)[1:-1, 1:-1] > 0
    n, l2, st, _ = cv2.connectedComponentsWithStats(frame.astype(np.uint8), connectivity=4)
    frame = l2 == 1 + int(st[1:, 4].argmax())
    return np.median(L[frame & _band(frame, 1.5, 1e9)], axis=0), frame, core


def _split(L, region, grad, cap=45):
    """Frame/cell split of one region. None when the region is a single surface."""
    # colour of the rim: robust mode of the band just inside the outline
    band = _band(region, 2.2, 6.0)
    px = L[band]
    if len(px) < 40:
        return None
    _, lb, ce = cv2.kmeans(px.astype(np.float32), min(3, len(px)), None, (3, 30, 0.3), 2, cv2.KMEANS_PP_CENTERS)
    k = np.bincount(lb.ravel()).argmax()
    c = np.median(px[lb.ravel() == k], axis=0)
    D = _dist(L, c)
    core = cv2.erode(np.pad(region.astype(np.uint8), 1), np.ones((3, 3), np.uint8), iterations=3)[1:-1, 1:-1] > 0
    if core.sum() < 40:
        return None
    v = D[core]                       # blurred rim pixels say nothing about what is inside
    t = threshold_otsu(np.clip(v, 0, 90))
    t = float(np.clip(t, 7, cap))
    lo, hi = v[v < t], v[v >= t]
    if len(hi) < 0.0004 * len(v) or len(hi) < 25 or np.median(hi) - np.median(lo) < 12:
        return None
    frame = region & (D < t)
    if (frame & band).sum() < 0.8 * band.sum():
        return "mixed" if len(px) else None
    # soft transitions are reflections or shading, not geometry
    ed = frame & ndi.binary_dilation(region & ~frame) & ndi.binary_erosion(region, iterations=2)
    if ed.sum() and np.median(grad[ed]) < 0.13 * (np.median(hi) - np.median(lo)):
        return None
    # the rim must be one connected structure
    n, l2, st, _ = cv2.connectedComponentsWithStats(frame.astype(np.uint8), connectivity=4)
    main = 1 + int(st[1:, 4].argmax())
    frame = l2 == main
    rest = region & ~frame & core
    if rest.sum() < 25:
        return None
    return c, frame, core


def _surface(L, comp):
    b = _band(comp, 2.0, 1e9)
    return np.median(L[b], axis=0), np.percentile(np.abs(L[b][:, 0] - np.median(L[b][:, 0])), 75)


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
    d = float(np.median(bgdist[_band(comp, 2.0, 1e9)]))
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
    grad = np.sqrt(sum(cv2.Sobel(g[..., i], cv2.CV_32F, 1, 0, scale=.125) ** 2 +
                       cv2.Sobel(g[..., i], cv2.CV_32F, 0, 1, scale=.125) ** 2 for i in range(3)))
    bgdist = bg.distance(L)
    surf = bg.surface() if bg.uniform else None
    if not bg.uniform:
        min_px = max(min_px, 160)             # texture specks in a busy photo are not cutouts
    nodes = []

    def add(**k):
        k["id"] = f"r{len(nodes) + 1}"
        nodes.append(k)
        return k

    def visit(region, outer_col, parent, depth):
        area = int(region.sum())
        res = _split(L, region, grad, 24 if strict else 45) if depth < 4 else None
        if res is None or isinstance(res, str):
            res = _split_by_background(L, region, fg if depth == 0 and bg.uniform else None)
        if res is None:
            med, _ = _surface(L, region)
            out = outline(L, region, med, outer_col)
            if out is None:
                return
            hull = cv2.contourArea(cv2.convexHull(out.astype(np.float32)))
            cls, conf, why, med = leaf_class(L, region, bgdist, bg.uniform, outer_col, area / max(hull, 1))
            add(kind="cell", cls=cls, confidence=conf, reason=why, lab=med, outline=out, parent=parent, area=area)
            return
        col, frame, core = res
        out = outline(L, region, col, outer_col)
        if out is None:
            return
        node = add(kind="structure", cls="auto", confidence=.8, reason="", lab=col, outline=out,
                   parent=parent, area=int(frame.sum()))
        rest = region & ~frame
        n, lb, st, _ = cv2.connectedComponentsWithStats(rest.astype(np.uint8), connectivity=4)
        for i in range(1, n):
            if st[i, 4] < min_px:
                continue
            comp = lb == i
            if (comp & core).sum() < 0.25 * st[i, 4]:         # only edge blur
                continue
            # frame-coloured specks inside a cell belong to the cell
            visit(ndi.binary_fill_holes(comp) if depth == 0 and st[i, 4] > 60 * min_px else comp,
                  col, node["id"], depth + 1)

    # See-through holes already removed from `fg` by background colour must be put back:
    filled = ndi.binary_fill_holes(fg)
    n, lb, st, _ = cv2.connectedComponentsWithStats(filled.astype(np.uint8), connectivity=4)
    order = sorted(range(1, n), key=lambda i: (st[i, 0], st[i, 1]))
    for i in order:
        if st[i, 4] < 6 * min_px:
            continue
        comp = lb == i
        ring = ndi.binary_dilation(comp, iterations=6) & ~ndi.binary_dilation(comp, iterations=2)
        oc = np.median(L[ring], axis=0) if ring.any() else np.array([0, 0, 0], np.float32)
        if not ring.any():                                   # partition fills the image
            c = _surface(L, comp)[0]
            oc = c + np.array([60 if c[0] < 50 else -60, 0, 0], np.float32)
        visit(comp, oc, None, 0)
    return nodes
