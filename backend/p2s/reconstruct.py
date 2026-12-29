"""Regions in pixels + known size -> separate, named, editable components in millimetres.

Model axes: x across, y up, z towards the viewer. Origin: centre of the base line.
"""
import itertools
import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union
from .cad import solids
from .vision import members as M
from .vision.curves import fit_closed, points, transform
from .imaging.normalize import true_colour
from .vision import materials
from .vision.materials import is_round

BOX_DEPTHS = [12, 15, 20, 25, 30, 40, 50, 60, 75, 80, 100, 120, 150]


def scale_of(an, width=None, height=None):
    x0, y0, x1, y1 = an["bounds"]
    est = {}
    if width and height:
        sx, sy = width / (x1 - x0), height / (y1 - y0)
    elif width:
        sx = width / (x1 - x0)
        sy = round(sx * (y1 - y0)) / (y1 - y0)                # whole millimetres
        est["height"] = "from the picture's proportions"
    elif height:
        sy = height / (y1 - y0)
        sx = round(sy * (x1 - x0)) / (x1 - x0)
        est["width"] = "from the picture's proportions"
    else:
        sy = 2400 / (y1 - y0)
        sx = round(sy * (x1 - x0)) / (x1 - x0)
        est["height"] = est["width"] = "no size given: assumed 2400 mm high"
    return sx, sy, est


def _wall(w):
    return 1.2 if w <= 25 else 1.6 if w <= 40 else 2.0 if w <= 60 else 3.0


def _near(v, opts):
    return float(min(opts, key=lambda o: abs(o - v)))


def _try(f, *a):
    try:
        return f(*a)
    except Exception as e:                                    # treat it as a cut sheet instead
        print(f"profile search stopped: {type(e).__name__}: {e}")
        return [], 0.0


def _safe_fit(raw, px, tol=None):
    """Curve fit, but never at the cost of the shape: fall back to the traced points."""
    raw = np.asarray(raw, float)
    path = fit_closed(raw, px, tol)
    a, b = Polygon(raw).buffer(0), Polygon(points(path, .3))
    share = .08 if len(path) <= 10 and all(q["t"] == "L" for q in path) else .02      # straight sides may cut off nicks
    if b.is_valid and a.symmetric_difference(b).area < max(share * a.area, 2.5 * px * px + .4 * px * a.length):
        return path
    q = np.asarray(_main(a).simplify(.25 * px).exterior.coords)
    return [dict(t="L", p=[q[i].tolist(), q[i + 1].tolist()]) for i in range(len(q) - 1)]


def _ring(path):
    q = np.asarray(_main(Polygon(points(path, .4)).buffer(0)).simplify(.2).exterior.coords)
    return q


def _closes(outline, holes, t):
    c = dict(id="t", type="sheet", outline=outline, holes=holes, thickness=t, position=[0, 0, 0], rotation=[0, 0, 0])
    try:
        m = solids.mesh(c, {})
        return solids.closed(m) and solids.solid(c, {})[0].is_valid
    except Exception:
        return False


def _centre(path):
    p = points(path, 0.5)
    c = (p.min(0) + p.max(0)) / 2
    return c, transform(path, lambda q: q - c)


def build(an, L, width=None, height=None, step=lambda *a: None):
    sx, sy, dim_est = scale_of(an, width, height)
    x0, y0, x1, y1 = an["bounds"]
    px = (sx + sy) / 2
    mm = lambda o: np.c_[(np.asarray(o)[:, 0] - (x0 + x1) / 2) * sx, (y1 - np.asarray(o)[:, 1]) * sy]
    R = {r["id"]: r for r in an["regions"]}
    kids = {k: [r for r in R.values() if r["parent"] == k] for k in [None, *R]}
    comps, notes, ids, polys = [], [], itertools.count(1), {}
    wall_h = (y1 - y0) * sy

    def material(kind, lab):
        return materials.material(kind, true_colour(lab, an.get("tone")))

    def add(name, cat, group, **k):
        c = dict(id=f"c{next(ids)}", name=name, category=cat, group=group, rotation=[0, 0, 0], visible=True,
                 joins=[], mitres=[], estimated={}, confidence=1.0)
        c.update(k)
        comps.append(c)
        return c

    def sheet(name, cat, group, outline, holes, t, why, mat, r, z=0.0):
        c, loc = _centre(outline)
        hs = [dict(id=f"h{i + 1}", kind="circle" if h[0]["t"] == "C" else "shape", path=transform(h, lambda q: q - c))
              for i, h in enumerate(holes)]
        if not _closes(loc, hs, t):                           # exact traced points instead of fitted curves
            f = lambda q: [dict(t="L", p=[a.tolist(), b.tolist()]) for a, b in itertools.pairwise(_ring(q))]
            loc = f(loc)
            hs = [{**h, "path": f(h["path"])} for h in hs]
        return add(name, cat, group, type="sheet", outline=loc, holes=hs, thickness=float(t),
                   position=[float(c[0]), float(c[1]), z], material=mat, region=r["id"], confidence=r["confidence"],
                   estimated=dict(thickness=why, depth_position="assumed centred on the frame"))

    def to_poly(r):
        if r["id"] not in polys:
            polys[r["id"]] = _main(Polygon(mm(r["outline"])))
        return polys[r["id"]]

    def infill(r, opening, z=0.0):
        """Glass or solid sheet filling one opening."""
        cls = r["cls"]
        if cls in ("open", "ignore"):
            return
        poly = opening if opening is not None else to_poly(r)
        fine = opening is not None
        fit = lambda g: _safe_fit(np.asarray(g.exterior.coords), 1.0 if fine else px, 0.12 if fine else None)
        area = poly.area / 1e6
        if cls in ("glass", "fluted_glass"):
            framed = opening is not None
            t = (8 if area < 2.2 else 10) if framed else (10 if wall_h <= 2500 else 12)
            why = f"typical for {'framed' if framed else 'frameless'} panes {'under' if area < 2.2 else 'over'} 2.2 m²; not visible in the picture"
            mat = material(cls, r["lab"])
            n = sum(c["category"] == "glass" for c in comps) + 1
            nm = f"{'Fluted glass' if cls == 'fluted_glass' else 'Glass'} panel {n}"
            if not framed:
                sheet(nm, "glass", "Glass panels", fit(poly), [], t, why, mat, r, z)
                return
            gap = 3.0 if min(poly.bounds[2] - poly.bounds[0], poly.bounds[3] - poly.bounds[1]) > 60 else 1.0
            inner = _main(poly.buffer(-gap, join_style="mitre"))
            if inner.is_empty or inner.area < .3 * poly.area:  # sliver: no room for a gasket
                sheet(nm, "glass", "Glass panels", fit(poly), [], t, why, mat, r, z)
                return
            pane = fit(inner)
            sheet(nm, "glass", "Glass panels", pane, [], t, why, mat, r, z)
            g = sheet(f"Glazing gasket {n}", "gasket", "Glazing gaskets", fit(poly), [pane], t + 6,
                      "assumed: the glass-to-frame joint is not visible", material("rubber", r["lab"]), r, z)
            g["confidence"] = .5
            return
        wood = cls == "wood_panel"
        small = poly.area < 0.004 * (x1 - x0) * sx * wall_h
        n = sum(c["category"] in ("panel", "fitting") for c in comps) + 1
        sheet(f"Fitting {n}" if small else f"{'Wood' if wood else 'Metal'} panel {n}", "fitting" if small else "panel",
              "Hardware and fittings" if small else "Solid panels", fit(poly), [], 18 if wood else 2,
              "typical board thickness" if wood else "typical sheet thickness", material("wood" if wood else "metal", r["lab"]), r, z)

    def structure(r, opening, depth):
        ch = kids[r["id"]]
        poly = to_poly(r)
        solid = poly
        for c in ch:
            solid = solid.difference(to_poly(c))
        solid = _main(solid)
        want, mem, score = r["cls"], [], 0.0
        if want != "cnc" and (want == "frame" or not M.looks_like_sheet(solid)):
            mem, score = _try(M.decompose, solid, px, None if r["parent"] else (-(x1 - x0) * sx / 2, 0.0, (x1 - x0) * sx / 2, wall_h))
            if want != "frame" and (score < .82 or len(mem) > 160):
                mem = []
            if mem and score < .95:
                notes.append(f"The frame matches its traced outline by {score:.0%}. Check it with the picture overlay.")
        if mem:
            frame(r, mem, score, poly)
            u = unary_union([m.shape(.08) for m in mem]).buffer(.02).buffer(-.02)
            opens = [Polygon(h) for g in getattr(u, "geoms", [u]) for h in g.interiors]
            for c in ch:
                p = to_poly(c)
                best = max(opens, key=lambda o: o.intersection(p).area, default=None)
                ok = best is not None and best.intersection(p).area > .85 * p.union(best).area
                if c["kind"] == "structure":
                    guard(structure, c, best if ok else None, depth + 1)
                else:
                    guard(infill, c, best if ok else None)
            return
        # a cut sheet: keep every contour exactly as traced
        n = sum(c["category"] == "cnc" for c in comps) + 1
        cut = [c for c in ch if c["kind"] == "cell" and c["cls"] != "ignore" or c["kind"] == "structure"]
        holes = [_safe_fit(mm(c["outline"]), px) for c in cut]
        out = _safe_fit(np.asarray(opening.exterior.coords), 1.0, .12) if opening is not None else _safe_fit(mm(r["outline"]), px)
        if r["parent"] is None and len(kids[None]) == 1 and out[0]["t"] != "C":
            bx = np.array([-(x1 - x0) * sx / 2, 0.0]), np.array([(x1 - x0) * sx / 2, wall_h])

            def snap(q):                                      # outer edges land exactly on the size entered
                q = np.asarray(q, float).copy()
                for a in (0, 1):
                    for e in (bx[0][a], bx[1][a]):
                        if abs(q[a] - e) < 2.5 * px:
                            q[a] = e
                return q.tolist()
            out = [{**s, "p": [snap(q) if k in (0, len(s["p"]) - 1) or s["t"] == "L" else q for k, q in enumerate(s["p"])]} for s in out]
        lab = r["lab"]
        chroma = np.hypot(lab[1], lab[2])
        pale = lab[0] > 80 and chroma < 14
        t, why = (12, "typical for a painted MDF jali") if pale else (3, "typical laser-cut metal sheet")
        s = sheet(f"CNC panel {n}" if holes else f"Panel {n}", "cnc" if holes else "panel",
                  "CNC decorative panels" if holes else "Solid panels", out, holes, t,
                  why + "; not visible in the picture", material("metal", lab), r)
        s["confidence"] = .9
        for c in cut:                                         # backing glass etc. behind the cutouts
            if c["kind"] == "structure":
                guard(structure, c, None, depth + 1)
            elif c["cls"] not in ("open", "ignore") and to_poly(c).area > 0.02 * poly.area:
                guard(infill, c, None)

    def frame(r, mem, score, poly):
        bx0, by0, bx1, by1 = poly.bounds
        inner = r["parent"] is not None
        W = max(m.w for m in mem)
        if an["method"] == "frame colour":                    # busy photo: bars of another colour are background
            pxl = lambda m: np.c_[points(m.path(), .5)[:, 0] / sx + (x0 + x1) / 2, y1 - points(m.path(), .5)[:, 1] / sy]
            stray = [m for m in mem if np.linalg.norm(_colour(L, pxl(m), r["lab"]) - r["lab"]) > 20]
            if stray and len(stray) < .6 * len(mem):
                mem[:] = [m for m in mem if m not in stray]
                notes.append(f"{len(stray)} background shapes that did not match the frame colour were left out.")
                for m in mem:
                    m.joins = [j for j in m.joins if j not in stray]
        of = {}
        count = {}
        topx = lambda q: np.c_[q[:, 0] / sx + (x0 + x1) / 2, y1 - q[:, 1] / sy]
        rnd = {id(m): is_round(L, topx(points(m.path(), .5)), m.w / px)[0] for m in mem}
        for m in mem:                                         # round posts stand between box rails, not through them
            for o in list(m.joins):
                if m.kind == o.kind == "L" and rnd[id(o)] and not rnd[id(m)] and abs(m.u @ o.u) < .1:
                    a, b = m.c + m.u * m.t0, m.c + m.u * m.t1
                    x = o.c + o.u * ((m.c - o.c) @ o.u)
                    if np.linalg.norm(a - x) < np.linalg.norm(b - x):
                        m.t0 -= o.w / 2
                    else:
                        m.t1 += o.w / 2
                    t = (m.c - o.c) @ o.u
                    if abs(t - o.t0) < abs(t - o.t1): o.t0 = t
                    else: o.t1 = t
                    m.joins.remove(o)
                    o.joins.append(m)
        for m in sorted(mem, key=lambda m: (not m.outer, m.kind != "L", abs(m.u[1]) < .9 if m.kind == "L" else 0, *_mid(m))):
            path = m.path()
            c, loc = _centre(path)
            if m.kind == "L":
                vert, lev = abs(m.u[1]) > .999, abs(m.u[0]) > .999
                if m.outer and vert:
                    nm, k = ("Left" if m.c[0] < (bx0 + bx1) / 2 else "Right") + " vertical profile", "frame"
                elif m.outer and lev:
                    nm, k = ("Top" if m.c[1] > (by0 + by1) / 2 else "Bottom") + " horizontal profile", "frame"
                else:
                    nm, k = ("Internal vertical profile" if vert else "Internal horizontal profile" if lev else "Angled profile"), "profile"
            else:
                nm, k = {"C": "Ring profile", "A": "Arc profile", "S": "Curved profile"}[m.kind], "curved"
            if inner:
                nm = "Inner frame " + nm.lower()
            count[nm] = count.get(nm, 0) + 1
            grp = {"frame": "Main outer frame", "profile": "Internal metal profiles", "curved": "Curved components"}[k]
            pxp = np.c_[points(path, .5)[:, 0] / sx + (x0 + x1) / 2, y1 - points(path, .5)[:, 1] / sy]
            est = dict(wall="standard tube wall; hidden inside the profile", length="")
            est.pop("length")
            if rnd[id(m)]:
                sec = dict(type="round", width=round(m.w, 2), depth=round(m.w, 2), wall=_wall(m.w))
                est["section"] = "shading looks like a round pipe"
            else:
                sec = dict(type="box", width=round(m.w, 2), depth=_near(W, BOX_DEPTHS), wall=_wall(m.w))
                est["depth"] = "assumed equal to the main frame width; a front view does not show it"
                est["section"] = "assumed hollow box section"
                if m.w < 9:
                    sec.update(type="flat", wall=0)
                    est["section"] = "too thin for a tube: solid flat bar"
            lab = _colour(L, pxp, r["lab"])
            of[id(m)] = add(nm if count[nm] == 1 else f"{nm} {count[nm]}", k, grp, type="member", path=loc, section=sec,
                            position=[round(float(c[0]), 3) + 0.0, round(float(c[1]), 3), 0.0], material=material("metal", lab), region=r["id"],
                            confidence=round(score, 3), estimated=est,
                            mitres=[dict(p=(np.subtract(p, c)).tolist(), n=list(map(float, n))) for p, n in m.mitres])
        multi = [n for n, k in count.items() if k > 1]
        for c in of.values():
            if c["name"] in multi:
                c["name"] += " 1"
        for m in mem:
            of[id(m)]["joins"] = [of[id(j)]["id"] for j in m.joins if id(j) in of]

    def guard(f, r, *a):
        n = len(comps)
        try:
            f(r, *a)
        except Exception as e:
            print(f"region {r['id']} skipped: {type(e).__name__}: {e}")
            if len(comps) == n:
                notes.append("One small area could not be built and was left out. Compare the model with the picture overlay.")

    for i, r in enumerate(kids[None]):
        step(f"Building part {i + 1} of {len(kids[None])}", .1 + .5 * i / len(kids[None]))
        guard(structure if r["kind"] == "structure" else infill, r, *((None, 0) if r["kind"] == "structure" else (None,)))
    notes[:] = list(dict.fromkeys(notes))
    depths = [r["depth_hint"] for r in R.values() if r.get("depth_hint") is not None]
    if depths:
        for c in comps:
            c["depth_hint"] = R[c["region"]].get("depth_hint")
    order = ["Main outer frame", "Internal metal profiles", "Curved components", "CNC decorative panels", "Glass panels",
             "Glazing gaskets", "Solid panels", "Hardware and fittings"]
    comps.sort(key=lambda c: order.index(c["group"]))
    return dict(version=1, units="mm", width=(x1 - x0) * sx, height=wall_h, estimated=dim_est, mm_per_px=[sx, sy],
                origin_px=[(x0 + x1) / 2, y1], components=comps, notes=notes)


def _colour(L, p, usual):
    """Each bar gets its own colour, but noise must not make identical bars differ."""
    i = np.round(p).astype(int)
    ok = (i[:, 0] >= 0) & (i[:, 1] >= 0) & (i[:, 0] < L.shape[1]) & (i[:, 1] < L.shape[0])
    u = np.linspace(0, 1, 60)
    k = np.linspace(0, 1, len(p))
    q = np.c_[np.interp(u, k, p[:, 0]), np.interp(u, k, p[:, 1])].round().astype(int)
    q = q.clip(0, [L.shape[1] - 1, L.shape[0] - 1])
    c = np.median(L[q[:, 1], q[:, 0]], axis=0) if ok.any() else np.asarray(usual)
    return np.asarray(usual) if np.linalg.norm(c - usual) < 14 else np.round(c / 4) * 4


def _mid(m):
    """Left to right, then top to bottom, so numbering reads like a drawing."""
    p = points(m.path(), 5)
    c = (p.min(0) + p.max(0)) / 2
    return (round(c[0] / 20), -c[1]) if m.kind != "L" or abs(m.u[1]) > .9 else (-round(c[1] / 20), c[0])


def _main(g):
    g = g.buffer(0)
    return max(g.geoms, key=lambda q: q.area) if hasattr(g, "geoms") and len(g.geoms) else g
