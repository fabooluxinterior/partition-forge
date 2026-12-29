"""Split a flat outline into the parts it is made of: bent rings, rods, and the plates they carry."""
import numpy as np
import shapely
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union


def _list(g):
    return [q for q in getattr(g, "geoms", [g]) if q.geom_type == "Polygon" and not q.is_empty]


def _band(hole, solid, n=240):
    """Thickness of material around a hole, measured outwards all round it."""
    ring = Polygon(hole.exterior).simplify(.2).exterior
    if not ring.is_ccw:
        ring = shapely.reverse(ring)
    t = np.linspace(0, ring.length, n, endpoint=False)
    p = shapely.get_coordinates(shapely.line_interpolate_point(ring, t))
    q = shapely.get_coordinates(shapely.line_interpolate_point(ring, (t + .8) % ring.length))
    d = q - p
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    out = np.c_[d[:, 1], -d[:, 0]]
    far = max(np.ptp(p[:, 0]), np.ptp(p[:, 1])) * .2
    rays = shapely.linestrings(np.stack([p - out * .05, p + out * far], 1))
    cut = shapely.intersection(rays, solid)
    w = []
    for g, a in zip(cut, p):
        s = [k for k in getattr(g, "geoms", [g]) if k.geom_type == "LineString" and not k.is_empty and k.distance(shapely.Point(a)) < 1]
        w.append(s[0].length if s else 0)
    return np.array(w)


def rings(solid, px):
    """Closed frames of even width with rounded corners, one inside the other.
    Returns (list of (outer, inner) polygons, what is left) or None when there are not at least two."""
    found, rest = [], solid
    if not 1 <= len(solid.interiors) <= 40:
        return None
    holes = [Polygon(h) for h in solid.interiors]
    todo = [h for h in holes if h.area > .02 * Polygon(solid.exterior).area]
    while todo:
        h = todo.pop(0)
        if h.area < .955 * h.convex_hull.area or len(h.simplify(1.5 * px).exterior.coords) < 9:
            continue                                          # not one clean opening, or square corners: made of straight bars
        w = _band(h, solid)
        t = float(np.median(w))
        if t < 2 * px or (np.abs(w - t) < max(.28 * t, 1.5 * px)).mean() < .72:
            continue
        outer = h.buffer(t, quad_segs=32)
        found.append((outer, h))
        # the next frame out: everything up to it counts as its opening
        gap = [k for k in holes if k is not h and k.distance(outer) < 1.6 * px and not outer.contains(k.representative_point())]
        if gap:
            nxt = unary_union([outer, *gap]).buffer(4 * px).buffer(-4 * px)
            nxt = max(_list(nxt), key=lambda g: g.area)
            nxt = Polygon(nxt.exterior)
            if nxt.area > 1.03 * outer.area:
                todo.append(nxt)
    if not any(a is not b and i.contains(o) for a in found for b in found for i, o in [(a[1], b[0])]):
        return None
    rest = solid.difference(unary_union([o.difference(i) for o, i in found]).buffer(1.2 * px))
    rest = [g for g in _list(rest) if g.area > 10 * px * px and 2 * g.area / g.length > 1.05 * px and (g.convex_hull.area < 1.5 * g.area or g.area > 200 * px * px)]
    return found, rest


def plates(solid, px):
    """Wide plates carried by thin rods. Returns (plates, thin remainder, rod width) or None."""
    x0, y0, x1, y1 = solid.bounds
    side = max(x1 - x0, y1 - y0)
    # local width along the shape, from how much survives when it is shaved
    r = np.geomspace(max(1.5 * px, .001 * side), .06 * side, 22)
    a = np.array([solid.buffer(-q).buffer(q).area for q in r]) / solid.area
    lost = -np.diff(a)
    best = None
    for i in range(1, len(lost) - 3):                         # rods vanish, then nothing more goes for a while
        gone = 1 - a[i + 1]
        calm = lost[i + 1:i + 3].sum()
        if .01 < gone < .45 and calm < .5 * gone and (best is None or calm / gone < best[0]):
            best = (calm / gone, r[i + 1])
    if best is None:
        return None
    q = best[1] * 1.12
    open_ = _list(solid.buffer(-q).buffer(q, quad_segs=16))
    if len(open_) < 3:
        return None
    left = _list(solid.difference(unary_union(open_).buffer(.02)))
    own = [[o] for o in open_]
    thin = []
    for g in left:                                            # clipped corners go back to their plate
        near = [i for i, o in enumerate(open_) if o.distance(g) < .1]
        if len(near) == 1 and g.area < 1.3 * q * q:
            own[near[0]].append(g.buffer(.05))
        elif g.area > 6 * px * px:
            thin.append(g)
    P = [max(_list(unary_union(o)), key=lambda g: g.area) for o in own]
    return P, thin, 2 * q


def rods(thin, carried, px, decompose, bar_of):
    """Rods seen between the plates they carry: pieces on one line are one rod running behind the plates.
    Returns (members, leftover polygons)."""
    from .members import Member
    mem, odd = [], []
    for g in thin:
        b = bar_of(g)
        if b is not None:
            mem.append(b)
            continue
        r = np.asarray(g.minimum_rotated_rectangle.exterior.coords)
        e = sorted((np.linalg.norm(r[1] - r[0]), np.linalg.norm(r[2] - r[1])))
        if e[1] < 1.8 * e[0] and len(g.exterior.coords) > 5 and carried and sum(p.distance(g) < px for p in carried) > 1:
            continue                                          # a neck between two plates: the rod shows there
        stem = _stem(g, px, bar_of)
        if stem:
            mem.append(stem[0])
            odd += stem[1]
            continue
        m, s = decompose(g)
        if m and s > .7:
            for q in m:
                q.joins, q.mitres = [], []
            mem += m
        else:
            odd.append(g)
    if not carried:
        for m in mem:                                         # reach the ring they are welded to
            m.t0, m.t1 = m.t0 - 1.3 * px, m.t1 + 1.3 * px
        _butt(mem, px)
        return mem, odd
    cover = unary_union([*carried, *thin]).buffer(4 * px)
    again = True
    while again:
        again = False
        for i, a in enumerate(mem):
            for j in range(i + 1, len(mem)):
                b = mem[j]
                if a.kind != "L" or b.kind != "L" or abs(a.u @ b.u) < .995:
                    continue
                n = np.array([-a.u[1], a.u[0]])
                pa, pb = (k.c + k.u * (k.t0 + k.t1) / 2 for k in (a, b))
                apart_ = abs((pb - pa) @ a.u)                 # a photo is never perfectly upright
                if abs((pb - pa) @ n) > .5 * max(a.w, b.w) + .02 * apart_:
                    continue
                t = sorted([a.t0, a.t1, *sorted(((b.c + b.u * b.t0 - a.c) @ a.u, (b.c + b.u * b.t1 - a.c) @ a.u))])
                s = shapely.LineString([a.c + a.u * t[0], a.c + a.u * t[-1]])
                if s.intersection(cover).length < .97 * s.length:
                    continue
                big = a if a.length > b.length else b
                c = a.c + n * ((pb - a.c) @ n) * b.length / (a.length + b.length)
                mem[i] = Member("L", c + a.u * np.linspace(t[0], t[-1], 9)[:, None], big.w)
                mem.pop(j)
                again = True
                break
            if again:
                break
    x0, y0, x1, y1 = cover.bounds
    bars = [m for m in mem if m.kind == "L" and abs(m.u[0]) > .95 and m.length > .4 * (x1 - x0)]
    if len(bars) >= 2:                                        # a rod seen at one end only still runs from bar to bar
        lo, hi = min(b.c[1] for b in bars), max(b.c[1] for b in bars)
        up = sorted((m for m in mem if m.kind == "L" and abs(m.u[1]) > .97 and m.length > 1.5 * m.w), key=lambda m: -m.length)
        done = []
        for m in up:
            p = m.c + m.u * (m.t0 + m.t1) / 2
            if any(abs(p[0] - q.c[0]) < .7 * m.w + .02 * (hi - lo) for q in done):
                mem.remove(m)
                continue
            s = shapely.LineString([(p[0], lo), (p[0], hi)])
            if m.length < .9 * (hi - lo) and s.intersection(cover).length > .85 * s.length:
                k = Member("L", np.c_[np.full(9, p[0]), np.linspace(lo, hi, 9)], m.w)
                mem[mem.index(m)] = k
                m = k
            done.append(m)
        if len(done) > 2:                                     # the bars reach past the outermost rods
            e0, e1 = min(q.c[0] - q.w / 2 for q in done), max(q.c[0] + q.w / 2 for q in done)
            for b in bars:
                t = sorted(((e0 - b.c[0]) / b.u[0], (e1 - b.c[0]) / b.u[0]))
                b.t0, b.t1 = min(b.t0, t[0]), max(b.t1, t[1])
    mem = [m for m in mem if m.length > .035 * max(x1 - x0, y1 - y0)]
    main = [m for m in mem if m.length > .5 * (y1 - y0) and abs(m.u[1]) > .9]
    if len(main) > 2:                                         # the same stock for every rod
        w = float(np.median([m.w for m in main]))
        for m in main:
            m.w = w
    _butt(mem, px)
    return mem, odd


def _stem(g, px, bar_of):
    """A rod with a flange on its end: (rod, [flange])."""
    b = bar_of(g, 1.2, .2)
    if b is None or b.length < 2 * b.w:
        return None
    rest = [q for q in _list(g.difference(b.shape(px / 2).buffer(1.2 * px))) if q.area > 6 * px * px]
    n = np.array([-b.u[1], b.u[0]])
    if not 1 <= len(rest) <= 4:
        return None
    ends = []
    for q in rest:
        t = (np.asarray(q.exterior.coords) - b.c) @ b.u
        k = -1 if t.mean() < (b.t0 + b.t1) / 2 else 1
        if t.max() - t.min() > .45 * b.length or min(abs(t.min() - b.t0), abs(t.max() - b.t1)) > 3 * px:
            return None
        ends.append((k, t.min(), t.max()))
    caps = []
    for k in {e[0] for e in ends}:
        lo, hi = min(e[1] for e in ends if e[0] == k), max(e[2] for e in ends if e[0] == k)
        lo, hi = (min(lo, b.t0), hi) if k < 0 else (lo, max(hi, b.t1))
        o = (np.asarray(g.exterior.coords) - b.c)
        s = o[(o @ b.u > lo - px) & (o @ b.u < hi + px)] @ n
        caps.append(Polygon([b.c + b.u * t + n * v for t, v in ((lo, s.min()), (hi, s.min()), (hi, s.max()), (lo, s.max()))]))
        if k < 0:
            b.t0 = hi
        else:
            b.t1 = lo
    return b, caps


def _butt(mem, px):
    """A rod stops at the face of the bar it meets."""
    for a in mem:
        for b in mem:
            if a is b or a.kind != "L" or b.kind != "L" or abs(a.u @ b.u) > .5:
                continue
            for end in (0, 1):
                p = a.c + a.u * (a.t1 if end else a.t0)
                n = np.array([-b.u[1], b.u[0]])
                across, along = (p - b.c) @ n, (p - b.c) @ b.u
                if abs(across) < b.w / 2 + 2 * px and b.t0 - a.w < along < b.t1 + a.w:
                    k = a.u @ n
                    face = -np.sign(k if end else -k) * b.w / 2      # the near face, coming along the rod
                    t = ((b.c + n * face) - a.c) @ n / k
                    if end and t > a.t0 + a.w and b.length >= a.w * 1.5:
                        a.t1 = t
                    elif not end and t < a.t1 - a.w and b.length >= a.w * 1.5:
                        a.t0 = t


def apart(found):
    """Two rings that touch meet along a line instead of running into each other."""
    from shapely.geometry import box
    out = [list(f) for f in found]
    for i in range(len(out)):
        for j in range(i + 1, len(out)):
            a, b = out[i][0], out[j][0]
            x = a.intersection(b)
            if x.is_empty or a.contains(b.centroid) or b.contains(a.centroid):
                continue
            x0, y0, x1, y1 = x.bounds
            big = 1e6
            if x1 - x0 > y1 - y0:
                m = (y0 + y1) / 2
                hi, lo = box(-big, m, big, big), box(-big, -big, big, m)
                up = a.centroid.y > b.centroid.y
            else:
                m = (x0 + x1) / 2
                hi, lo = box(m, -big, big, big), box(-big, -big, m, big)
                up = a.centroid.x > b.centroid.x
            out[i][0], out[j][0] = a.intersection(hi if up else lo), b.intersection(lo if up else hi)
    return out
