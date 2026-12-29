"""Decompose a frame outline into individual profiles (straight, arc, ring, spline).

Skeleton -> clean pieces -> each piece measured against the real sub-pixel outline
(left edge to right edge) -> pieces of the same bar joined -> joints resolved.
All units are millimetres except where marked px.
"""
import math
import numpy as np, cv2
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from skimage.morphology import skeletonize
from .curves import fit_circle, points, sample, fit_open

ANG = math.radians


class Member:
    def __init__(s, kind, pts, width):
        s.kind, s.pts, s.w = kind, np.asarray(pts, float), float(width)
        s.joins, s.mitres, s.outer, s.flow, s.src = [], [], False, [], None
        s.fit()

    def fit(s):
        if s.kind == "L":
            c = s.pts.mean(0)
            u = np.linalg.svd(s.pts - c, full_matrices=False)[2][0]
            t = (s.pts - c) @ u
            if abs(u[0]) < abs(u[1]) and u[1] < 0 or abs(u[0]) >= abs(u[1]) and u[0] < 0:
                u, t = -u, -t
            for ax in (0, 1):                                 # square up nearly plumb/level bars
                if abs(u[ax]) < 0.014:
                    u = np.eye(2)[1 - ax]
                    t = (s.pts - c) @ u
            s.c, s.u, s.t0, s.t1 = c, u, t.min(), t.max()
        elif s.kind in "AC":
            s.o, s.r = fit_circle(s.pts)
            if s.kind == "A":
                a = np.unwrap(np.arctan2(*(s.pts - s.o).T[::-1]))
                s.a0, s.a1 = a[0], a[-1]

    @property
    def length(s):
        return dict(L=lambda: s.t1 - s.t0, A=lambda: abs(s.a1 - s.a0) * s.r, C=lambda: 2 * math.pi * s.r,
                    S=lambda: LineString(s.pts).length)[s.kind]()

    def path(s):
        if s.kind == "L":
            return [{"t": "L", "p": [(s.c + s.u * s.t0).tolist(), (s.c + s.u * s.t1).tolist()]}]
        if s.kind == "C":
            return [{"t": "C", "c": s.o.tolist(), "r": float(s.r)}]
        if s.kind == "A":
            f = lambda a: [float(s.o[0] + s.r * math.cos(a)), float(s.o[1] + s.r * math.sin(a))]
            return [{"t": "A", "p": [f(s.a0), f((s.a0 + s.a1) / 2), f(s.a1)]}]
        n = min(len(s.pts), max(5, int(s.length / max(s.w, 1) * 1.5)), 60)
        i = np.linspace(0, len(s.pts) - 1, n).round().astype(int)
        return [{"t": "S", "p": s.pts[i].tolist()}]

    def shape(s, tol=0.3):
        g = band(s.path(), s.w, tol)
        for p, n in s.mitres:
            g = g.intersection(half_plane(p, n))
        return g


def band(path, w, tol=0.3):
    if path[0]["t"] == "C":
        c = Point(path[0]["c"])
        q = max(16, int(math.pi / 2 / math.acos(max(0, 1 - tol / max(path[0]["r"] + w, 1)))))
        return c.buffer(path[0]["r"] + w / 2, q).difference(c.buffer(max(path[0]["r"] - w / 2, 0), q))
    return LineString(points(path, tol)).buffer(w / 2, cap_style="flat", join_style="mitre")


def half_plane(p, n, R=1e5):
    p, n = np.asarray(p, float), np.asarray(n, float) / np.linalg.norm(n)
    t = np.array([-n[1], n[0]])
    return Polygon([p + t * R, p - t * R, p - t * R + n * R, p + t * R + n * R])


# ---------------------------------------------------------------- skeleton ---

def _trace(sk):
    """Skeleton pixels -> branches as lists of (y, x). Closed loops included."""
    pts = set(map(tuple, np.argwhere(sk)))
    nb = lambda p: [(p[0] + i, p[1] + j) for i in (-1, 0, 1) for j in (-1, 0, 1)
                    if (i or j) and (p[0] + i, p[1] + j) in pts]
    deg = {p: len(nb(p)) for p in pts}
    node = {p for p in pts if deg[p] != 2}
    out, seen = [], set()
    for p in node:
        for q in nb(p):
            if (p, q) in seen:
                continue
            line, a, b = [p, q], p, q
            seen.add((p, q))
            while b not in node:
                c = [r for r in nb(b) if r != a and r not in line[-3:]]
                if not c:
                    break
                a, b = b, min(c, key=lambda r: abs(r[0] - b[0]) + abs(r[1] - b[1]))
                line.append(b)
            seen.add((b, line[-2]))
            out.append(line)
    used = {p for l in out for p in l}
    rest = pts - used - node
    while rest:
        p = next(iter(rest))
        line = [p]
        rest.discard(p)
        while True:
            c = [r for r in nb(line[-1]) if r in rest]
            if not c:
                break
            q = min(c, key=lambda r: abs(r[0] - line[-1][0]) + abs(r[1] - line[-1][1]))
            line.append(q)
            rest.discard(q)
        if len(line) > 12:
            out.append(line + [line[0]])
    return out


def _measure(poly, p, n, reach):
    """Distances from centre point p to the outline on both sides."""
    g = LineString([p - n * reach, p + n * reach]).intersection(poly)
    best = None
    for q in getattr(g, "geoms", [g]):
        if q.geom_type != "LineString" or q.is_empty:
            continue
        t = [(np.asarray(c) - p) @ n for c in q.coords]
        a, b = min(t), max(t)
        if a <= 1e-6 and b >= -1e-6 or best is None:
            best = (a, b)
    return best


def _segments(poly):
    out = []
    for ring in [poly.exterior, *poly.interiors]:
        c = np.asarray(ring.coords)[:, :2]
        out.append(np.stack([c[:-1], c[1:]], 1))
    return np.concatenate(out)


def _measure_many(seg, C, N, reach):
    """_measure for many centre points at once. Returns left/right distances, NaN where outside."""
    lo, hi = C.min(0) - reach, C.max(0) + reach
    a, b = seg[:, 0], seg[:, 1]
    k = np.all((np.maximum(a, b) >= lo) & (np.minimum(a, b) <= hi), axis=1)
    a, d = a[k], (b - a)[k]
    L, R = np.full(len(C), np.nan), np.full(len(C), np.nan)
    if not len(a):
        return L, R
    for s in range(0, len(C), 64):
        c, n = C[s:s + 64], N[s:s + 64]
        w = a[None] - c[:, None]
        det = n[:, None, 0] * -d[None, :, 1] + n[:, None, 1] * d[None, :, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (w[..., 0] * -d[None, :, 1] + w[..., 1] * d[None, :, 0]) / det
            u = (n[:, None, 0] * w[..., 1] - n[:, None, 1] * w[..., 0]) / det
        ok = (np.abs(det) > 1e-12) & (u >= 0) & (u < 1)
        t = np.where(ok, t, np.nan)
        pos = np.where(t >= 0, t, np.inf)
        neg = np.where(t < 0, t, -np.inf)
        inside = (np.isfinite(pos).sum(1) % 2) == 1           # odd number of crossings ahead: inside the metal
        r, l = pos.min(1), neg.max(1)
        good = inside & (r < reach) & (l > -reach)
        L[s:s + 64], R[s:s + 64] = np.where(good, l, np.nan), np.where(good, r, np.nan)
    return L, R


def _pieces(poly, px):
    """Clean centreline pieces with sub-pixel width, from the outline polygon."""
    x0, y0, x1, y1 = poly.bounds
    k = 1 / px
    W, H = int((x1 - x0) * k) + 9, int((y1 - y0) * k) + 9
    m = np.zeros((H, W), np.uint8)
    to = lambda c: np.round(((np.asarray(c)[:, :2] - [x0, y0]) * k + 3.5) * 16).astype(np.int32)
    cv2.fillPoly(m, [to(poly.exterior.coords)], 1, shift=4)
    for h in poly.interiors:
        cv2.fillPoly(m, [to(h.coords)], 0, shift=4)
    dist = cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    br = _trace(skeletonize(m > 0))
    ends = {}
    for b in br:
        for e in (b[0], b[-1]):
            ends[e] = ends.get(e, 0) + 1
    out = []
    for b in br:
        q = np.array(b, float)
        loop = b[0] == b[-1] and len(b) > 12
        L = np.linalg.norm(np.diff(q, axis=0), axis=1).sum()
        h0, h1 = dist[b[0]], dist[b[-1]]
        free = [ends.get(b[0], 0) < 2, ends.get(b[-1], 0) < 2]
        if not loop and any(free) and L < 1.7 * max(h0, h1):
            continue                                          # corner spur
        hw = float(np.median(dist[tuple(np.array(b).T)]))
        mm = (q[:, ::-1] - 3.5 + 0.5) * px + [x0, y0]
        out.append((mm, hw * px, loop, free))
    return out


def _smooth(p, k=5):
    if len(p) < k + 2:
        return p
    w = np.ones(k) / k
    q = np.stack([np.convolve(np.pad(p[:, j], k // 2, mode="edge"), w, "valid") for j in (0, 1)], 1)
    q[0], q[-1] = p[0], p[-1]
    return q


def _split_bends(p, hw, px):
    """Cut a centreline at sharp bends (frame corners)."""
    s = max(3, int(1.3 * hw / px))
    if len(p) < 4 * s:
        return [p]
    i = np.arange(s, len(p) - s)
    a, b = p[i] - p[i - s], p[i + s] - p[i]
    t = np.abs(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1)))
    cuts = []
    for k in np.argsort(-t):
        if t[k] < ANG(32):
            break
        if all(abs(i[k] - c) > 1.5 * s for c in cuts):
            cuts.append(int(i[k]))
    out, a = [], 0
    for c in sorted(cuts) + [len(p) - 1]:
        if c - a > 2:
            out.append(p[a:c + 1])
        a = c
    return out


def _refine(seg, p, hw, px):
    """Move centreline points to the true middle and read the true width there."""
    q = _smooth(p, 7)
    u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    far = u[-1]
    trim = min(1.4 * hw, 0.3 * far)
    n = int(np.clip((far - 2 * trim) / (2 * px), 5, 160))
    v = np.linspace(trim, far - trim, n)
    e = max(1.5 * px, 0.6 * hw)
    at = lambda t: np.c_[np.interp(t, u, q[:, 0]), np.interp(t, u, q[:, 1])]
    C, D = at(v), at(np.minimum(v + e, far)) - at(np.maximum(v - e, 0))
    m = np.linalg.norm(D, axis=1)
    C, D = C[m > 1e-9], D[m > 1e-9] / m[m > 1e-9, None]
    if len(C) < 3:
        return None
    nrm = np.c_[-D[:, 1], D[:, 0]]
    l, r = _measure_many(seg, C, nrm, 4 * hw + 2 * px)
    ok = np.isfinite(l) & np.isfinite(r)
    C, W = C[ok] + nrm[ok] * ((l + r) / 2)[ok, None], (r - l)[ok]
    if len(W) < 3:
        return None
    w = np.median(W)
    ok = np.abs(W - w) < max(0.12 * w, 1.2 * px)
    if ok.sum() < 3:
        return None
    return C[ok], float(np.median(W[ok])), float(np.std(W) / w)


def looks_like_sheet(poly):
    """Many holes that are not rectangles: a cut panel, not a welded frame."""
    hs = [Polygon(h) for h in poly.interiors]
    if len(hs) < 12:
        return False
    if len(hs) <= 60:                                         # a heavy outer frame with thin straight bars is welded, whatever the angles
        P = np.array(hs, dtype=object)
        straight = np.mean([len(h.simplify(.02 * h.length ** .5 * h.area ** .25).exterior.coords) <= 7 for h in hs])
        a, b = shapely.STRtree(P).query_nearest(P, exclusive=True, all_matches=False)
        rib = float(np.median(shapely.distance(P[a], P[b])))
        band = float(shapely.distance(poly.exterior, P).min())
        if straight > .8 and rib > 0 and band > 1.35 * rib:
            return False
    rect = sum(h.area / max(h.minimum_rotated_rectangle.area, 1e-6) > 0.93 for h in hs) / len(hs)
    return rect < 0.5


def decompose(poly, px, box=None):
    """Polygon with holes (mm) -> list of Member, plus fit score 0..1."""
    raw = []
    poly = poly.simplify(.03 * px)
    seg = _segments(poly)
    for p, hw, loop, free in _pieces(poly, px):
        if loop:
            c, r = fit_circle(p)
            if np.abs(np.linalg.norm(p - c, axis=1) - r).max() < max(2.2 * px, 0.02 * r):
                m = _refine(seg, p, hw, px)
                if m:
                    raw.append(Member("C", m[0], m[1]))
                    continue
            # start the loop at a bend so corners split cleanly
            s = max(3, int(1.3 * hw / px))
            i = np.arange(len(p) - 1)
            a, b = p[i] - p[(i - s) % len(i)], p[(i + s) % len(i)] - p[i]
            k = int(np.abs(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1))).argmax())
            p = np.r_[p[k:-1], p[:k + 1]]
        for q in _split_bends(p, hw, px):
            m = _refine(seg, q, hw, px)
            if not m:
                continue
            C, w, cv = m
            for s in fit_open(C, max(0.9 * px, 0.02 * w)):
                pts = sample(s, px)
                if s["t"] == "S":
                    raw.append(Member("S", pts, w))
                    continue
                on = C[[np.min(np.linalg.norm(pts - c, axis=1)) < 2 * px or s["t"] == "L" and
                        np.linalg.norm(c - np.array(s["p"][0])) + np.linalg.norm(c - np.array(s["p"][1]))
                        < 1.001 * np.linalg.norm(np.subtract(*s["p"])) + px for c in C]]
                on = on if len(on) > 3 else np.linspace(s["p"][0], s["p"][-1], 5)
                raw.append(Member(s["t"], on, w))
    if not raw:
        return [], 0.0
    # stubby pieces are usually the blob where bars meet, not bars: judge them last
    main = [m for m in raw if m.length > 1.6 * m.w or m.kind == "C"]
    stubs = [m for m in raw if m not in main]
    if not main:
        main, stubs = raw, []
    mem = _merge(main, poly, px)
    mem = _drop_explained(mem, px)
    if stubs:
        have = unary_union([m.shape(px / 2) for m in mem]).buffer(1.2 * px)
        for m in stubs:
            g = m.shape(px / 2).intersection(poly)
            free = g.difference(have)
            if free.area > 0.5 * m.w * m.w and free.area > 0.6 * m.shape(px / 2).area:
                mem.append(m)
                have = have.union(g)
    _same_widths(mem, px)
    _extend_free(mem, poly, px)
    mem = _repair(_dedupe(mem, px), poly, px)
    _tangent_ends(mem, px)
    x0, y0, x1, y1 = poly.bounds
    for m in mem:
        if m.kind == "L" and max(abs(m.u)) > 0.999:
            v, lo, hi = (m.c[0], x0, x1) if abs(m.u[1]) > .9 else (m.c[1], y0, y1)
            m.outer = min(v - lo, hi - v) < 0.8 * m.w
    _tidy(mem, px, box)
    mem = _joints(mem, px)
    u = unary_union([m.shape() for m in mem])
    score = 1 - u.symmetric_difference(poly).area / poly.area
    return mem, float(max(0, score))


def _covered(poly, g):
    return g.length < 1e-6 or g.intersection(poly).length > 0.985 * g.length


def _merge(mem, poly, px):
    """Join pieces of one bar that a junction had split apart."""
    grown = poly.buffer(0.6 * px)
    again = True
    while again:
        again = False
        mem.sort(key=lambda m: -m.length)
        for i in range(len(mem)):
            for j in range(i + 1, len(mem)):
                a, b = mem[i], mem[j]
                if abs(a.w - b.w) > max(0.16 * max(a.w, b.w), 1.5 * px):
                    continue
                if a.kind == b.kind == "L":
                    short = b.length < 2.5 * b.w
                    if abs(a.u[0] * b.u[1] - a.u[1] * b.u[0]) > math.sin(ANG(9 if short else 3)):
                        continue
                    n = np.array([-a.u[1], a.u[0]])
                    if np.abs((b.pts - a.c) @ n).max() > max(0.14 * a.w, 1.3 * px):
                        continue
                    t = (b.pts - a.c) @ a.u
                    gap = sorted([a.t0, a.t1, t.min(), t.max()])[1:3]
                    if not _covered(grown, LineString([a.c + a.u * gap[0], a.c + a.u * gap[1]])):
                        continue
                    mem[i] = Member("L", np.r_[a.pts, b.pts], np.average([a.w, b.w], weights=[a.length, b.length]))
                elif a.kind in "AC" and b.kind in "AC" or a.kind in "AC" and b.kind in "LS" and b.length < 0.6 * a.length:
                    d = np.abs(np.linalg.norm(b.pts - a.o, axis=1) - a.r)
                    if d.max() > max(0.12 * a.w, 1.6 * px):
                        continue
                    pts = np.r_[a.pts, b.pts]
                    o, r = fit_circle(pts)
                    if np.abs(np.linalg.norm(pts - o, axis=1) - r).max() > max(0.12 * a.w, 1.8 * px):
                        continue
                    an = np.sort(np.arctan2(*(pts - o).T[::-1]))
                    gaps = np.r_[np.diff(an), an[0] + 2 * math.pi - an[-1]]
                    k = int(gaps.argmax())
                    full = []
                    for g0, g in zip(an, gaps):               # is every gap filled with material?
                        if g * r > 3 * px:
                            v = np.linspace(g0, g0 + g, 24)
                            full.append(_covered(grown, LineString(np.c_[o[0] + r * np.cos(v), o[1] + r * np.sin(v)])))
                    w = np.average([a.w, b.w], weights=[a.length, b.length])
                    if all(full):
                        mem[i] = Member("C", pts, w)
                    elif sum(not f for f in full) == 1:
                        v = np.roll(an, -(k + 1))
                        v = np.unwrap(v)
                        mem[i] = Member("A", np.c_[o[0] + r * np.cos(v), o[1] + r * np.sin(v)], w)
                    else:
                        continue
                else:
                    continue
                mem.pop(j)
                again = True
                break
            if again:
                break
    return mem


def _drop_explained(mem, px):
    """Remove fragments of junction blobs that longer bars already account for."""
    mem = sorted(mem, key=lambda m: -m.length)
    keep = []
    for m in mem:
        g = m.shape(px / 2)
        rest = g
        if keep:
            rest = g.difference(unary_union([k.shape(px / 2) for k in keep]).buffer(1.2 * px))
        if m.length < 6 * m.w and rest.area < 0.35 * g.area:
            continue
        if m.length < 0.6 * m.w:
            continue
        keep.append(m)
    return keep


def _same_widths(mem, px):
    todo = sorted(mem, key=lambda m: m.w)
    while todo:
        g = [m for m in todo if m.w - todo[0].w < max(1.3 * px, 0.05 * todo[0].w)]
        w = float(np.average([m.w for m in g], weights=[m.length for m in g]))
        w = round(w) if px > .5 and w > 8 else round(w, 1)    # finer than a pixel is not real information
        for m in g:
            m.w = float(w)
        todo = [m for m in todo if m not in g]


def _extend_free(mem, poly, px):
    """Run every straight end out to where the material really stops."""
    far = max(poly.bounds[2] - poly.bounds[0], poly.bounds[3] - poly.bounds[1])
    for m in mem:
        if m.kind != "L":
            continue
        mid = m.c + m.u * (m.t0 + m.t1) / 2
        n = np.array([-m.u[1], m.u[0]])
        res = []
        for off in (-.3, 0, .3):
            r = _measure(poly, mid + n * off * m.w, m.u, far)
            if r:
                res.append(r)
        if res:
            t = (m.t0 + m.t1) / 2
            m.t0 = min(m.t0, t + float(np.median([r[0] for r in res])))
            m.t1 = max(m.t1, t + float(np.median([r[1] for r in res])))


def _dedupe(mem, px):
    """Two pieces of one bar that were both extended over the same length are one bar."""
    keep = []
    for m in sorted(mem, key=lambda m: -m.length):
        for o in keep:
            if m.kind == o.kind == "L" and abs(m.u @ o.u) > math.cos(ANG(3)):
                e = np.array([m.c + m.u * m.t0, m.c + m.u * m.t1])
                off = np.abs((e - o.c) @ [-o.u[1], o.u[0]]).max()
                t = np.sort((e - o.c) @ o.u)
                if off < .35 * o.w + px and min(t[1], o.t1) - max(t[0], o.t0) > .5 * m.length:
                    o.t0, o.t1 = min(o.t0, t[0]), max(o.t1, t[1])
                    break
        else:
            keep.append(m)
    return keep


def bar_of(g, ratio=6, fill=.45):
    """A long thin piece of outline as one straight bar, or None."""
    q = g.minimum_rotated_rectangle
    if g.envelope.area < (1.05 if ratio > 3 else 1.6) * q.area:       # upright or level unless it clearly is not
        q = g.envelope
    r = np.asarray(q.exterior.coords)
    a, b = r[1] - r[0], r[2] - r[1]
    if np.linalg.norm(a) < np.linalg.norm(b):
        a, b = b, a
    long, wide = np.linalg.norm(a), np.linalg.norm(b)
    if long < ratio * wide or g.area < fill * long * wide:
        return None
    u, c = a / long, np.asarray(g.centroid.coords[0])
    if min(abs(u)) < .03:
        u = np.round(u)
    n = np.array([-u[1], u[0]])
    w = [q for t in np.linspace(-.45, .45, 31) if (q := _measure(g, c + u * long * t, n, 2 * wide))]
    if len(w) < 12:
        return None
    lo, hi = np.median(np.array(w), axis=0)
    t = (np.asarray(g.exterior.coords) - c) @ u
    c = c + n * (lo + hi) / 2
    return Member("L", c + np.linspace(t.min(), t.max(), 9)[:, None] * u, float(hi - lo))


def fit_between(mem, room):
    """End each loose bar just where it meets its neighbours, on both of its edges."""
    far = max(room.bounds[2] - room.bounds[0], room.bounds[3] - room.bounds[1])
    for m in mem:
        m.joins, m.mitres = [], []
        if m.kind != "L":
            continue
        t, n = (m.t0 + m.t1) / 2, np.array([-m.u[1], m.u[0]])
        r = [q for k in (-.48, 0, .48) if (q := _measure(room, m.c + m.u * t + n * k * m.w, m.u, far))]
        if len(r) == 3:
            lo, hi = t + max(q[0] for q in r), t + min(q[1] for q in r)
            if hi - lo > .6 * m.length:
                m.t0, m.t1 = lo, hi


def rhythm(mem, metal, px):
    """Parallel loose bars are one product: same width, same spacing. Pieces of one bar are joined, and a bar
    missing from the rhythm is put back where the picture shows metal along its line."""
    if len(mem) < 5 or any(m.kind != "L" for m in mem):
        return mem
    main = max(mem, key=lambda m: sum(k.length for k in mem if abs(k.u @ m.u) > .999))
    u = np.array(main.u) if main.u[1] > 0 else -np.array(main.u)
    n = np.array([-u[1], u[0]])
    par = [m for m in mem if abs(m.u @ u) > .9985 and m.length > 5 * m.w]
    if len(par) < 5:
        return mem
    w = float(np.median([m.w for m in par]))
    row = sorted(((float(m.c @ n), *sorted(((m.c + m.u * m.t0) @ u, (m.c + m.u * m.t1) @ u)), m) for m in par), key=lambda q: q[0])
    bars = []
    for o, a, b, m in row:                                    # pieces on one line
        if bars and o - bars[-1][0] < 1.2 * w:
            p = bars[-1]
            keep = o if b - a > p[2] - p[1] else p[0]
            bars[-1] = [keep, min(a, p[1]), max(b, p[2])]
        else:
            bars.append([o, a, b])
    step = float(np.median(np.diff([q[0] for q in bars])))
    fat = metal.buffer(.6 * px)
    more = []
    for p, q in zip(bars, bars[1:]):
        k = int(round((q[0] - p[0]) / step))
        if 2 <= k <= 4 and abs((q[0] - p[0]) / step - k) < .2:
            for i in range(1, k):
                o, a, b = (np.array(p) * (k - i) + np.array(q) * i) / k
                s = LineString([n * o + u * a, n * o + u * b])
                if s.buffer(.6 * w, cap_style="flat").intersection(fat).area > .3 * w * s.length:
                    more.append([o, a, b])
    out = [] if len(bars) > 5 else [m for m in mem if m not in par and not any(abs(m.c @ n - o) < 1.5 * w and abs(m.u @ u) > .98 for o, _, _ in bars)]
    for o, a, b in bars + more:
        m = Member("L", n * o + u * np.linspace(a, b, 9)[:, None], w)
        m.outer = False
        out.append(m)
    return out


def _repair(mem, poly, px):
    """Check the bars against the outline: drop what is not on metal, add straight bars that were missed."""
    fat = poly.buffer(.5 * px)
    keep = []
    for m in sorted(mem, key=lambda m: -m.length):
        g = m.shape(px / 2)
        if g.intersection(fat).area < .8 * g.area:
            continue
        if keep and m.kind == "L" and m.length < 14 * m.w:    # a crooked splinter lying on real bars
            near = [k for k in keep if k.kind == "L" and k.length > 2 * m.length and .9 < abs(k.u @ m.u) < .9998]
            if near and g.difference(unary_union([k.shape(px / 2) for k in near]).buffer(px)).area < .6 * g.area:
                continue
        keep.append(m)
    rest = poly.difference(unary_union([m.shape(px / 2) for m in keep]).buffer(.8 * px)) if keep else poly
    new = []
    for g in getattr(rest, "geoms", [rest]):
        if g.is_empty or g.area < 12 * px * px:
            continue
        r = np.asarray(g.minimum_rotated_rectangle.exterior.coords)
        a, b = r[1] - r[0], r[2] - r[1]
        if np.linalg.norm(a) < np.linalg.norm(b):
            a, b = b, a
        long, wide = np.linalg.norm(a), np.linalg.norm(b)
        if long < 3 * wide or g.area < .6 * long * wide or keep and long < .05 * keep[0].length:
            continue
        c, u = r[:4].mean(0), a / long
        if min(abs(u)) < .02:
            u = np.round(u)
        w = [q[1] - q[0] for t in np.linspace(-.35, .35, 9) if (q := _measure(poly, c + u * long * t, np.array([-u[1], u[0]]), 3 * wide))]
        if len(w) > 5:
            new.append(Member("L", c + u * np.linspace(-.5, .5, 7)[:, None] * long, float(np.median(w))))
    if new:
        _same_widths(keep + new, px)
        _extend_free(new, poly, px)
    return keep + new


def _tidy(mem, px, box):
    """Steps finer than the picture can show are noise: use clean half-millimetres, and land the
    outer faces exactly on the overall size that was entered."""
    r = lambda v: np.round(np.asarray(v) * 2) / 2 if px > .5 else np.asarray(v)
    for m in mem:
        if m.kind == "C":
            m.o, m.r = r(m.o), float(r(m.r))
        if m.kind != "L" or max(abs(m.u)) < .999:
            continue
        a = 0 if abs(m.u[1]) > .9 else 1                      # axis across the bar
        m.c = m.c.copy()
        for lo, hi, sg in ((box[a], None, 1), (None, box[a + 2], -1)) if box else ():
            e = lo if hi is None else hi
            if abs(m.c[a] - sg * m.w / 2 - e) < 1.5 * px:
                m.c[a] = e + sg * m.w / 2
                break
        else:
            m.c[a] = r(m.c[a])
        if box:
            for k in ("t0", "t1"):
                v = m.c[1 - a] + getattr(m, k)
                for e in (box[1 - a], box[3 - a]):
                    if abs(v - e) < 1.5 * px and not m.flow:
                        setattr(m, k, e - m.c[1 - a])


def _tangent_ends(mem, px):
    """A straight bar flowing into an arc or curve stops exactly where the curve starts."""
    for a in mem:
        if a.kind not in "AS":
            continue
        q = points(a.path(), .5)
        for e, d, i in ((q[0], q[0] - q[1], 0), (q[-1], q[-1] - q[-2], 1)):
            d = d / np.linalg.norm(d)
            for m in mem:
                if m.kind != "L" or abs(m.u @ d) < math.cos(ANG(12)):
                    continue
                n = np.array([-m.u[1], m.u[0]])
                t = (e - m.c) @ m.u
                if abs((e - m.c) @ n) > .2 * m.w + 2 * px or not m.t0 - 3 * m.w < t < m.t1 + 3 * m.w:
                    continue
                if a.kind == "A":                             # slide to the true tangent point
                    k = (a.o - m.c) @ m.u
                    if abs(k - t) < 3 * m.w:
                        t = k
                        x = m.c + m.u * t - a.o
                        v = math.atan2(x[1], x[0])
                        old = a.a1 if i else a.a0
                        v += 2 * math.pi * round((old - v) / (2 * math.pi))
                        if i: a.a1 = v
                        else: a.a0 = v
                if m.u @ d > 0:                               # the curve comes from below: bar starts here
                    m.t0 = t
                else:
                    m.t1 = t
                m.flow = getattr(m, "flow", []) + [a]


def _prio(m):
    """Which bar runs through at a joint: wider first, then verticals, then longer."""
    vert = m.kind == "L" and abs(m.u[1]) > 0.9
    return (m.kind == "L", round(m.w / 4), m.outer, vert, m.length)


def _ends_on_curve(o, m, px):
    """Does line o stop on curve m (not just brush past it)? Then end it on the centreline."""
    cl = LineString(points(m.path(), .5))
    hit = False
    for i in (0, 1):
        e = o.c + o.u * (o.t1 if i else o.t0)
        if cl.distance(Point(e)) > .75 * m.w + 2 * px:
            continue
        k = cl.project(Point(e))
        a, b = [np.array(cl.interpolate(np.clip(k + d, 0, cl.length)).coords[0]) for d in (-1, 1)]
        d = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        if abs(d @ o.u) > .8:                                 # running alongside
            continue
        out = o.u * (1 if i else -1)
        x = cl.intersection(LineString([e - out * 2 * m.w, e + out * 2 * m.w]))
        if x.is_empty:
            continue
        x = np.array((x.geoms[0] if hasattr(x, "geoms") else x).coords[0])
        if i: o.t1 = (x - o.c) @ o.u
        else: o.t0 = (x - o.c) @ o.u
        hit = True
    return hit


def _swallowed(bars, others):
    """Drop stubs left where a bar was cut at a crossing and nothing real remains beyond it."""
    for m in list(bars):
        if m.length < 1.7 * m.w and len(bars) > 1:
            rest = unary_union([o.shape() for o in [*bars, *others] if o is not m])
            if m.length < 1 or m.shape().intersection(rest).area > 0.6 * m.shape().area:
                bars.remove(m)
                for o in bars:
                    o.joins = [j for j in o.joins if j is not m]
    return bars


def _joints(mem, px):
    out, queue = [], sorted(mem, key=_prio, reverse=True)
    curves = [m for m in queue if m.kind != "L"]
    cleaned = False
    for m in queue:
        if m.kind != "L" and not cleaned:
            out, cleaned = _swallowed(out, curves), True
        stay = [m]
        if m.kind == "L":
            cuts = []
            for o in out:
                if o.kind != "L":
                    continue
                M = np.array([m.u, -o.u]).T
                det = abs(np.linalg.det(M))
                if det < 0.12:
                    continue
                t, s = np.linalg.solve(M, o.c - m.c)
                tol = (o.w / 2 + 2 * px) / det
                if not (o.t0 - m.w / det - 2 * px < s < o.t1 + m.w / det + 2 * px):
                    continue
                if abs(t - m.t0) < tol + px or abs(t - m.t1) < tol + px:
                    end = 0 if abs(t - m.t0) < abs(t - m.t1) else 1
                    oend = min(abs(s - o.t0), abs(s - o.t1)) < (m.w / 2 + 2 * px) / det + px
                    skew = det < math.sin(ANG(80))
                    if oend and skew and abs(m.w - o.w) < 0.3 * m.w:      # angled corner: mitre both bars
                        x = m.c + m.u * t
                        dm = m.u * (1 if end == 0 else -1)
                        do = o.u * (1 if abs(s - o.t0) < abs(s - o.t1) else -1)
                        k = dm - do
                        m.mitres.append((x.tolist(), k.tolist()))
                        o.mitres.append((x.tolist(), (-k).tolist()))
                        far = (m.w + o.w) / det
                        if end == 0: m.t0 = t - far
                        else: m.t1 = t + far
                        if abs(s - o.t0) < abs(s - o.t1): o.t0 = s - far
                        else: o.t1 = s + far
                    else:
                        if end == 0: m.t0 = t
                        else: m.t1 = t
                        m.joins.append(o)
                        if oend and det > .999 and not o.flow:               # flush corner: end the through bar at the outer face
                            if abs(s - o.t0) < abs(s - o.t1): o.t0 = s - m.w / 2
                            else: o.t1 = s + m.w / 2
                elif m.t0 < t < m.t1:
                    cuts.append((t, o))
            if cuts:
                cuts.sort(key=lambda c: c[0])
                e = [(m.t0, None)] + cuts + [(m.t1, None)]
                stay = []
                for (a, oa), (b, ob) in zip(e[:-1], e[1:]):
                    if b - a < 0.6 * m.w:
                        continue
                    q = Member("L", np.array([m.c + m.u * a, m.c + m.u * b]), m.w)
                    q.joins = [o for o in m.joins if o] + [o for o in (oa, ob) if o]
                    q.mitres, q.outer, q.flow = list(m.mitres), m.outer, m.flow
                    stay.append(q)
        else:
            g = m.shape()
            for o in out:
                if m in getattr(o, "flow", []) or m.src in getattr(o, "flow", []):
                    continue
                if o.kind == "L" and _ends_on_curve(o, m, px):  # a straight bar butting into the curve
                    o.joins.append(m)
                    continue
                if g.intersection(o.shape()).area > 0.02 * m.w * m.w:
                    m.joins.append(o)
                elif m.kind == "A" and o.kind == "L":         # arc end stopping at a bar
                    for i in (0, 1):
                        a = (m.a0, m.a1)[i]
                        e = m.o + m.r * np.array([math.cos(a), math.sin(a)])
                        if o.shape().distance(Point(e)) < 1.6 * m.w:
                            s = np.sign(m.a1 - m.a0) * (1 if i else -1)
                            for k in range(1, 60):
                                b = a + s * k * m.w / 15 / m.r
                                if o.shape().buffer(-o.w * .3).contains(Point(m.o + m.r * np.array([math.cos(b), math.sin(b)]))):
                                    if i: m.a1 = b
                                    else: m.a0 = b
                                    m.joins.append(o)
                                    break
        out += stay
    if not cleaned:
        out = _swallowed(out, [])
    # any remaining real overlap also becomes a joint
    sh = [m.shape() for m in out]
    for i, m in enumerate(out):
        for j in range(i):
            if out[j] not in m.joins and m not in out[j].joins and sh[i].intersects(sh[j]) and \
                    sh[i].intersection(sh[j]).area > 0.02 * min(m.w, out[j].w) ** 2 and m not in out[j].flow and not (m.mitres and out[j].mitres):
                m.joins.append(out[j])
    for m in out:
        g = m.shape().buffer(2 * px)
        m.joins = [o for k, o in enumerate(m.joins) if o not in m.joins[:k] and o is not m and g.intersects(o.shape())]
    return out
