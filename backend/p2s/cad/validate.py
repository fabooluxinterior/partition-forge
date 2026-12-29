"""Checks run before a model is shown: solids, joints, overlaps, and match with the picture."""
import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely.ops import unary_union
from . import solids as S


_feet = {}


def footprint(c, by):
    """Front-view outline of the built solid (world mm)."""
    m = S.mesh(c, by)
    k = (id(m), tuple(c["position"]), tuple(c["rotation"]))
    if k in _feet and _feet[k][0] is m:
        return _feet[k][1]
    v = m["v"] @ _rot(c["rotation"]).T + c["position"]
    tri = v[m["t"]]
    p, q = tri[:, 1, :2] - tri[:, 0, :2], tri[:, 2, :2] - tri[:, 0, :2]
    a = p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]
    top = v[:, 2].max()
    cap = (np.abs(tri[:, :, 2] - top) < 1e-4).all(1) & (np.abs(a) > 1e-6)
    if cap.any() and not any(c["rotation"]) and (c["type"] == "sheet" or c["section"]["type"] != "round"):
        g = shapely.coverage_union_all(shapely.polygons(tri[cap][:, :, :2]))       # the flat front face is the outline
    else:
        g = unary_union(shapely.polygons(tri[np.abs(a) > 1e-3][:, :, :2])).buffer(.02).buffer(-.02)
    g = g if g.is_valid else g.buffer(0)
    if len(_feet) > 800:
        _feet.clear()
    _feet[k] = (m, g)
    return g


def _rot(r):
    """Rotation matrix for X, then Y, then Z turns about the part's own axes (degrees)."""
    (a, b, c), (d, e, f) = np.cos(np.radians(r)), np.sin(np.radians(r))
    X = np.array([[1, 0, 0], [0, a, -d], [0, d, a]])
    Y = np.array([[b, 0, e], [0, 1, 0], [-e, 0, b]])
    Z = np.array([[c, -f, 0], [f, c, 0], [0, 0, 1]])
    return X @ Y @ Z


def run(model, analysis=None, step=lambda *a: None):
    comps = model["components"]
    by = {c["id"]: c for c in comps}
    issues, shape = [], {}
    bad = lambda c, level, msg, **k: issues.append(dict(ids=[c["id"]] if isinstance(c, dict) else c, level=level, message=msg, **k))
    tight = 0
    for i, c in enumerate(comps):
        step(f"Checking {c['name']}", .6 + .2 * i / len(comps))
        try:
            s = S.solid(c, by)
            shape[c["id"]] = [q.moved(S.loc(c)) for q in s]
            m = S.mesh(c, by)
            ok = S.closed(m) and m["volume"] > 0 and all(q.is_valid for q in s)
            tight += ok
            if not ok:
                bad(c, "error", f"{c['name']} is not a closed solid")
        except Exception as e:
            bad(c, "error", f"{c['name']} could not be built: {e}")
    ids = list(shape)
    foot, z = {}, {}
    for i in ids:
        m = S.mesh(by[i], by)
        w = (m["v"] @ _rot(by[i]["rotation"]).T + by[i]["position"])[:, 2]
        foot[i], z[i] = footprint(by[i], by), (float(w.min()), float(w.max()))
    touch = {i: set() for i in ids}
    tree = shapely.STRtree([foot[i] for i in ids])
    for a, b in zip(*tree.query([foot[i] for i in ids], predicate="dwithin", distance=1.5)):
        i, j = ids[a], ids[b]
        depth = min(z[i][1], z[j][1]) - max(z[i][0], z[j][0])
        if a >= b or depth < -1.5:
            continue
        touch[i].add(j)
        touch[j].add(i)
        both = foot[i].intersection(foot[j]).area             # front views overlap by more than a hair?
        if depth > .01 and both > max(4, .002 * min(foot[i].area, foot[j].area)):
            v = sum(sum(x.volume for x in S._solids(p.intersect(q))) for p in shape[i] for q in shape[j])
            small = min(sum(p.volume for p in shape[i]), sum(p.volume for p in shape[j]))
            if v > max(30, .002 * small):
                bad([i, j], "warning", f"{by[i]['name']} and {by[j]['name']} overlap by {v / 1000:.1f} cm³")
    if len(ids) > 1:
        for i in ids:
            if not touch[i] and by[i]["category"] not in ("glass", "panel"):
                bad(by[i], "warning", f"{by[i]['name']} is not touching any other part")
    rep = dict(issues=issues, solids=len(comps), watertight=int(tight))
    if analysis:
        step("Comparing with the picture", .85)
        rep["match"] = compare(model, analysis, by, shape)
        if rep["match"]["iou"] < .97:
            bad([], "warning", f"The model covers the traced shape by {rep['match']['iou']:.1%}. Switch on the picture overlay and check the edges.")
    return rep


def traced(model, an):
    """What the picture shows as solid material, in model mm."""
    sx, sy = model["mm_per_px"]
    ox, oy = model["origin_px"]
    f = lambda o: Polygon(np.c_[(np.array(o)[:, 0] - ox) * sx, (oy - np.array(o)[:, 1]) * sy]).buffer(0)
    R = an["regions"]
    out = unary_union([f(r["outline"]) for r in R if r["parent"] is None])
    for r in R:
        if r["cls"] in ("open", "ignore") and r["kind"] == "cell":
            out = out.difference(f(r["outline"]))
    for r in R:                                               # parts the user drew inside an opening
        if r.get("manual") and r["cls"] not in ("open", "ignore"):
            out = out.union(f(r["outline"]))
    return out


def compare(model, an, by, shape=None):
    T = traced(model, an)
    built = [footprint(c, by) for c in by.values() if shape is None or c["id"] in shape]
    U = unary_union(built).buffer(.3).buffer(-.3)
    iou = U.intersection(T).area / max(U.union(T).area, 1e-6)
    # distance from every traced edge point to the nearest model edge
    line = U.boundary
    shapely.prepare(line)
    pts = [shapely.line_interpolate_point(g, np.linspace(0, 1, max(8, int(min(200, g.length / 15))), endpoint=False), normalized=True)
           for g in getattr(T.boundary, "geoms", [T.boundary]) if g.length > 0]
    d = list(shapely.distance(line, np.concatenate(pts))) if pts and not line.is_empty else []
    d = np.array(d) if d else np.zeros(1)
    return dict(iou=float(iou), mean_mm=float(d.mean()), p95_mm=float(np.percentile(d, 95)), max_mm=float(d.max()),
                px_mm=float(np.mean(model["mm_per_px"])))
