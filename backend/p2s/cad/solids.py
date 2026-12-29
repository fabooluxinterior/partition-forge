"""Parametric component -> exact B-rep solid (OpenCascade through build123d)."""
import json
import math
from collections import OrderedDict
import numpy as np
import shapely
from shapely.geometry import Polygon
from build123d import (Axis, Edge, Face, Location, Plane, Pos, Solid, Vector, Wire)
from ..vision.curves import sample, arc_angles, points

BIG = 5000.0
_cache = OrderedDict()


def _v(p, z=0.0):
    return Vector(float(p[0]), float(p[1]), z)


def _edge(pr, z=0.0):
    if pr["t"] == "L":
        return Edge.make_line(_v(pr["p"][0], z), _v(pr["p"][1], z))
    if pr["t"] == "A":
        return Edge.make_three_point_arc(*[_v(p, z) for p in pr["p"]])
    if pr["t"] == "C":
        return Edge.make_circle(pr["r"], Plane(_v(pr["c"], z)))
    return Edge.make_spline([_v(p, z) for p in pr["p"]])


def wire(path, z=0.0):
    return Wire([_edge(p, z) for p in path])


def _slab(outer, inner, z0, z1):
    return Solid.extrude(Face(wire(outer, z0), [wire(h, z0) for h in inner]), Vector(0, 0, z1 - z0))


def _band_loops(path, half):
    """Outline of a bar of half-width `half` around its centreline."""
    p = path[0]
    if p["t"] == "C":
        return [{**p, "r": p["r"] + half}], ([[{**p, "r": p["r"] - half}]] if p["r"] > half else [])
    if p["t"] == "L":
        a, b = np.array(p["p"], float)
        u = (b - a) / np.linalg.norm(b - a)
        n = np.array([-u[1], u[0]]) * half
        q = [a + n, b + n, b - n, a - n]
        return [{"t": "L", "p": [q[i], q[(i + 1) % 4]]} for i in range(4)], []
    if p["t"] == "A":
        o, r, a0, sw = arc_angles(p["p"])
        f = lambda R, t: o + R * np.array([math.cos(a0 + sw * t), math.sin(a0 + sw * t)])
        i, e = max(r - half, 1e-3), r + half
        return [{"t": "A", "p": [f(e, 0), f(e, .5), f(e, 1)]}, {"t": "L", "p": [f(e, 1), f(i, 1)]},
                {"t": "A", "p": [f(i, 1), f(i, .5), f(i, 0)]}, {"t": "L", "p": [f(i, 0), f(e, 0)]}], []
    s = sample(p, .05)
    d = np.gradient(s, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    n = np.c_[-d[:, 1], d[:, 0]] * half
    k = np.linspace(0, len(s) - 1, min(len(s), max(12, 3 * len(p["p"])))).round().astype(int)
    A, B = (s + n)[k], (s - n)[k][::-1]
    return [{"t": "S", "p": A}, {"t": "L", "p": [A[-1], B[0]]}, {"t": "S", "p": B}, {"t": "L", "p": [B[-1], A[0]]}], []


def _pipe(path, r):
    p = path[0]
    if p["t"] == "C":
        return Solid.make_torus(p["r"], r, Plane(_v(p["c"])))
    s = sample(p, .05)
    d = s[1] - s[0]
    if p["t"] == "A":
        o, R, a0, sw = arc_angles(p["p"])
        d = np.array([-math.sin(a0), math.cos(a0)]) * np.sign(sw)
        f = Face(Wire([Edge.make_circle(r, Plane(_v(s[0]), z_dir=_v(d)))]))
        return Solid.revolve(f, abs(math.degrees(sw)), Axis(_v(o), (0, 0, 1 if sw > 0 else -1)))
    f = Face(Wire([Edge.make_circle(r, Plane(_v(s[0]), z_dir=_v(d)))]))
    if p["t"] == "L":
        return Solid.extrude(f, _v(s[-1] - s[0]))
    return Solid.sweep(f, wire(path))


def _longer(path, d):
    a, b = np.array(path[0]["p"], float)
    u = (b - a) / np.linalg.norm(b - a) * d
    return [{"t": "L", "p": [a - u, b + u]}]


def _raw(c, envelope=0):
    """Untrimmed member. envelope>0 gives the solid that a neighbour of that width must stop at."""
    s, path = c["section"], c["path"]
    if envelope and path[0]["t"] == "L":                      # a hair past the corner, so no sliver is left
        path = _longer(path, envelope / 2 + 1)
    w, d, t = s["width"], s["depth"], s.get("wall") or 0
    if s["type"] == "round":
        a = _pipe(path, w / 2)
        if not envelope and 0 < t < w / 2 - .2:
            a = _one(a.cut(_pipe(path, w / 2 - t)))
        return a
    if envelope:
        d = BIG
    a = _slab(*_band_loops(path, w / 2), -d / 2, d / 2)
    if not envelope and s["type"] == "box" and 0 < t < min(w, d) / 2 - .2:
        a = _one(a.cut(_slab(*_band_loops(path, w / 2 - t), -d / 2 + t, d / 2 - t)))
    return a


def _solids(x):
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        return [s for q in x for s in _solids(q)]
    return list(x.solids())


def _one(x):
    s = _solids(x)
    if not s:
        raise ValueError("nothing left of this part after cutting its joints")
    return max(s, key=lambda q: q.volume)


def loc(c):
    return Location(tuple(c["position"]), tuple(c["rotation"]))


def _sheet_solid(c, t):
    """Exact solid of a sheet. It must agree with the drawing it came from: a free curve can overshoot in
    the CAD kernel, and then its traced points are used instead."""
    P = sheet_polygon(c, .15)
    paths = [c["outline"], *[h["path"] for h in c["holes"]]]

    def good(s):
        return s.is_valid and abs(s.volume - P.area * t) < .004 * P.area * t + .05 * P.length * t * .1

    def straight(p, only=("S",)):
        out = []
        for q in p:
            v = sample(q, .15) if q["t"] in only else None
            out += [q] if v is None else [dict(t="L", p=[a.tolist(), b.tolist()]) for a, b in zip(v[:-1], v[1:])
                                          if np.linalg.norm(np.subtract(a, b)) > 1e-3]
        return out
    for k in (lambda p: p, straight):
        try:
            q = [k(p) for p in paths]
            s = _one(_slab(q[0], q[1:], -t / 2, t / 2))
            if good(s):
                return s
        except Exception:
            pass
    ln = lambda r: [dict(t="L", p=[list(a), list(b)]) for a, b in zip(r.coords[:-1], r.coords[1:])]
    P = P if P.is_valid else P.buffer(0)
    for e in (.02, .06, .15):                                 # near-duplicate points make edges too short for CAD
        q = P.simplify(e).buffer(0)
        q = max(getattr(q, "geoms", [q]), key=lambda g: g.area)
        q = Polygon(q.exterior, [h for h in q.interiors if Polygon(h).area > .5])
        try:
            s = _one(_slab(ln(q.exterior), [ln(r) for r in q.interiors], -t / 2, t / 2))
            if good(s):
                return s
        except Exception:
            pass
    raise ValueError("the exact CAD solid could not be made")


def _key(c, by):
    f = lambda q: {k: q.get(k) for k in ("type", "path", "section", "outline", "holes", "thickness", "mitres")}
    rel = [(f(by[j]), [a - b for a, b in zip(by[j]["position"], c["position"])], by[j]["rotation"], c["rotation"])
           for j in c.get("joins", []) if j in by]
    return json.dumps([f(c), rel], sort_keys=True, default=lambda a: np.asarray(a).tolist())


def solid(c, by):
    """Solids in the component's own axes. `by` maps id -> component, needed for joints."""
    k = _key(c, by)
    if k in _cache:
        _cache.move_to_end(k)
        return _cache[k]
    if c["type"] == "sheet":
        t = c["thickness"]
        res = [_sheet_solid(c, t)]
    else:
        a = _raw(c)
        for m in c.get("mitres", []):
            n = np.array(m["n"]) / np.linalg.norm(m["n"])
            pl = Plane(_v(m["p"]), x_dir=_v(n), z_dir=(0, 0, 1))
            box = Solid.make_box(BIG, 2 * BIG, 2 * BIG).moved(Pos(-BIG, -BIG, -BIG))
            a = _one(a.cut(box.moved(pl.location)))
        cutters = [_raw(by[j], c["section"]["width"]).moved(loc(c).inverse() * loc(by[j]))
                   for j in c.get("joins", []) if j in by and by[j]["type"] == "member"]
        s = _solids(a.cut(*cutters)) if cutters else [a]
        if not s:
            raise ValueError("this profile is completely inside the ones it joins")
        s.sort(key=lambda q: -q.volume)
        res = s[:1] if c["path"][0]["t"] == "L" else [q for q in s if q.volume > .05 * s[0].volume]
    _cache[k] = res
    while len(_cache) > 600:
        _cache.popitem(last=False)
    return res


_meshes = OrderedDict()


def closed(m):
    """Every edge shared by exactly two triangles."""
    if "closed" not in m:
        q = np.round(m["v"], 4)
        _, ix = np.unique(q, axis=0, return_inverse=True)
        t = ix.ravel()[m["t"]]
        t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0])]
        e = np.sort(np.concatenate([t[:, :2], t[:, 1:], t[:, ::2]]), axis=1)
        k = e[:, 0].astype(np.int64) * (len(q) + 1) + e[:, 1]
        m["closed"] = bool(len(k)) and bool((np.unique(k, return_counts=True)[1] == 2).all())
    return m["closed"]


def mesh(c, by, tol=0.25, ang=0.18):
    """Triangles plus true CAD edges for display, in the component's own axes. Remembered until the part changes."""
    k = (_key(c, by), tol, ang)
    if k not in _meshes:
        _meshes[k] = _mesh(c, by, tol, ang)
        while len(_meshes) > 600:
            _meshes.popitem(last=False)
    _meshes.move_to_end(k)
    return _meshes[k]


def sheet_polygon(c, tol=.15):
    """Flat outline of a sheet with its cutouts, in the component's own axes."""
    def ring(path):
        q = points(path, tol)
        P = Polygon(q)
        if not P.is_valid:                                    # two arcs can cross by a hair where they meet in a point
            g = max(getattr(P.buffer(0), "geoms", [P.buffer(0)]), key=lambda k: k.area)
            if abs(g.area - P.area) < .002 * P.area:
                return np.asarray(g.exterior.coords)
        return q
    return Polygon(ring(c["outline"]), [ring(h["path"]) for h in c["holes"]])


def _sheet_mesh(c, tol):
    """A flat sheet is a drawing pushed to a thickness: made directly, which stays fast with thousands of
    cutouts. The exact CAD solid (true arcs) is only built when a joint or a STEP file needs it."""
    P = sheet_polygon(c, tol)
    if not P.is_valid or P.area <= 0:
        raise ValueError("its cutouts touch or cross each other")
    t = c["thickness"] / 2
    tri = shapely.get_coordinates(shapely.constrained_delaunay_triangles(P)).reshape(-1, 4, 2)[:, :3]
    a = np.cross(np.c_[tri[:, 1] - tri[:, 0], np.zeros(len(tri))], np.c_[tri[:, 2] - tri[:, 0], np.zeros(len(tri))])[:, 2]
    tri[a < 0] = tri[a < 0][:, ::-1]
    up = np.concatenate([tri, np.full((*tri.shape[:2], 1), t)], 2)
    dn = np.concatenate([tri[:, ::-1], np.full((*tri.shape[:2], 1), -t)], 2)
    wall = []
    P = shapely.geometry.polygon.orient(P)
    for r in (P.exterior, *P.interiors):
        q = np.asarray(r.coords)
        p0, p1 = q[:-1], q[1:]
        lo = lambda p: np.c_[p, np.full(len(p), -t)]
        hi = lambda p: np.c_[p, np.full(len(p), t)]
        wall += [np.stack([lo(p0), lo(p1), hi(p1)], 1), np.stack([lo(p0), hi(p1), hi(p0)], 1)]
    f = np.concatenate([up, dn, *wall])
    v, ix = np.unique(np.round(f.reshape(-1, 3), 6), axis=0, return_inverse=True)
    E = []
    for path in [c["outline"], *[h["path"] for h in c["holes"]]]:
        for s in path:
            q = sample(s, tol)
            E += [np.c_[q, np.full(len(q), t)], np.c_[q, np.full(len(q), -t)]]
            if s["t"] != "C":
                E.append(np.array([[*q[0], -t], [*q[0], t]]))
    return dict(v=v, t=ix.reshape(-1, 3), edges=E, volume=float(P.area * 2 * t), lo=v.min(0), hi=v.max(0))


def _mesh(c, by, tol, ang):
    if c["type"] == "sheet":
        return _sheet_mesh(c, min(tol, .2))
    V, T, E, n = [], [], [], 0
    vol, lo, hi = 0.0, np.full(3, 1e9), np.full(3, -1e9)
    for s in solid(c, by):
        v, t = s.tessellate(tol, ang)
        v = np.array([(p.X, p.Y, p.Z) for p in v])
        V.append(v)
        T.append(np.array(t) + n)
        n += len(v)
        vol += s.volume
        lo, hi = np.minimum(lo, v.min(0)), np.maximum(hi, v.max(0))
        for e in s.edges():
            k = 2 if str(e.geom_type).endswith("LINE") and not str(e.geom_type).endswith("BSPLINE") else \
                int(np.clip(e.length / 6, 8, 64))
            E.append(np.array([(p.X, p.Y, p.Z) for p in e.positions(np.linspace(0, 1, k))]))
    return dict(v=np.concatenate(V), t=np.concatenate(T), edges=E, volume=vol, lo=lo, hi=hi)
