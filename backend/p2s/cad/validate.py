"""Checks run before a model is shown: solids, joints, overlaps, and match with the picture."""
import numpy as np
import trimesh
from shapely.geometry import Polygon
from shapely.ops import unary_union
from ..vision.curves import points
from . import solids as S


def footprint(c, by):
    """Front-view outline of the built solid (world mm)."""
    m = S.mesh(c, by)
    R = _rot(c["rotation"])
    v = m["v"] @ R.T + c["position"]
    tri = v[m["t"]][:, :, :2]
    p, q = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    a = np.abs(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0])
    ps = [Polygon(t) for t in tri[a > 1e-3]]
    return unary_union(ps).buffer(.02).buffer(-.02)


def _rot(r):
    from scipy.spatial.transform import Rotation
    return Rotation.from_euler("XYZ", r, degrees=True).as_matrix()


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
            t = trimesh.Trimesh(np.round(m["v"], 4), m["t"], process=True)
            t.update_faces(t.nondegenerate_faces())
            ok = all(q.is_valid for q in s) and t.is_watertight and m["volume"] > 0
            tight += ok
            if not ok:
                bad(c, "error", f"{c['name']} is not a closed solid")
        except Exception as e:
            bad(c, "error", f"{c['name']} could not be built: {e}")
    ids = list(shape)
    box = {i: (np.min([list(q.bounding_box().min) for q in shape[i]], 0), np.max([list(q.bounding_box().max) for q in shape[i]], 0)) for i in ids}
    touch = {i: set() for i in ids}
    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            i, j = ids[a], ids[b]
            if np.any(box[i][0] > box[j][1] + 1.5) or np.any(box[j][0] > box[i][1] + 1.5):
                continue
            near = min(p.distance_to(q) for p in shape[i] for q in shape[j])
            if near < 1.5:
                touch[i].add(j)
                touch[j].add(i)
            if near < 1e-3:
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
    d = []
    line = U.boundary
    from shapely.geometry import Point
    for g in getattr(T.boundary, "geoms", [T.boundary]):
        n = max(8, int(min(400, g.length / 12)))
        d += [line.distance(g.interpolate(t, normalized=True)) for t in np.linspace(0, 1, n, endpoint=False)]
    d = np.array(d) if d else np.zeros(1)
    return dict(iou=float(iou), mean_mm=float(d.mean()), p95_mm=float(np.percentile(d, 95)), max_mm=float(d.max()),
                px_mm=float(np.mean(model["mm_per_px"])))
