"""Regions in pixels + known size -> separate, named, editable components in millimetres.

Model axes: x across, y up, z towards the viewer. Origin: centre of the base line.
"""
import itertools
import cv2
import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union
from skimage.measure import find_contours
from .cad import solids
from .vision import members as M
from .vision.curves import fit_closed, points, transform
from .imaging.normalize import true_colour
from .vision import materials, parts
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


def _separate(holes, raws, outline, px):
    """Neighbouring cutouts must leave some metal between them, or the sheet cannot be made (or modelled)."""
    if not holes:
        return holes
    gap = .5 * px
    P = np.array([Polygon(points(h, .3)).buffer(0) for h in holes], dtype=object)
    edge = Polygon(points(outline, .3)).buffer(-gap)
    a, b = shapely.STRtree(P).query(P, predicate="dwithin", distance=gap)
    bad = {int(i) for i, j in zip(a, b) if i != j} | {i for i, p in enumerate(P) if not edge.contains(p)}
    if not bad:
        return holes
    Q = P.copy()
    for i in bad:
        Q[i] = Polygon(raws[i]).buffer(0)
    tree = shapely.STRtree(Q)
    out = list(holes)
    for i in sorted(bad):
        q = Q[i].intersection(edge)
        near = [Q[j] for j in tree.query(Q[i], predicate="dwithin", distance=gap) if j != i]
        if near:                                              # share the strip between them fairly
            q = q.buffer(-gap / 2).difference(unary_union(near).buffer(gap))
        q = _main(q)
        Q[i] = q
        if q.is_empty or q.area < 3 * px * px:
            out[i] = None
            continue
        c = np.asarray(q.simplify(.2 * px).exterior.coords)
        p = _safe_fit(c, px, .5 * px)
        if not Polygon(points(p, .3)).buffer(0).within(q.buffer(.35 * gap)):
            p = [dict(t="L", p=[c[k].tolist(), c[k + 1].tolist()]) for k in range(len(c) - 1)]
        out[i] = p
    return [h for h in out if h is not None]


def _slot(raw, px):
    """A slot with round ends, when that is what the outline is: two straight sides and two half circles."""
    a = Polygon(raw).buffer(0)
    if a.is_empty or a.geom_type != "Polygon":
        return None
    r = np.asarray(a.minimum_rotated_rectangle.exterior.coords)
    u, v = r[1] - r[0], r[2] - r[1]
    if np.linalg.norm(u) < np.linalg.norm(v):
        u, v = v, u
    long, wide = np.linalg.norm(u), np.linalg.norm(v)
    if wide < 1e-6 or not 1.25 < long / wide < 25:
        return None
    u, c = u / long, r[:4].mean(0)
    if min(abs(u)) < .035:                                    # upright or level, as drawn
        u = np.round(u)
        lo, hi = raw.min(0), raw.max(0)
        c = (lo + hi) / 2
    v, best = np.array([-u[1], u[0]]), None
    box = Polygon([c + s * u * long / 2 + t * v * wide / 2 for s, t in ((1, 1), (-1, 1), (-1, -1), (1, -1))])
    for w in (wide, .96 * wide, .92 * wide):
        h = (long - w) / 2
        g = LineString([c - u * h, c + u * h]).buffer(w / 2)
        d = g.symmetric_difference(a).area
        if best is None or d < best[0]:
            best = (d, w, h)
    d, w, h = best
    if d > .1 * a.area or d > .8 * box.symmetric_difference(a).area:
        return None
    if w > 12 * px:                                           # big enough to see whether each end is really round
        for s in (1, -1):
            e = c + s * u * (long / 2 - w / 4)
            end = Polygon([e + i * u * w / 4 + j * v * wide * .6 for i, j in ((1, 1), (-1, 1), (-1, -1), (1, -1))])
            if a.intersection(end).area > .44 * w * w:        # half a disc is .39, a square end .5
                return None
    p, q, k = c + u * h, c - u * h, w / 2
    l = lambda *z: [y.tolist() for y in z]
    return [dict(t="L", p=l(q - v * k, p - v * k)), dict(t="A", p=l(p - v * k, p + u * k, p + v * k)),
            dict(t="L", p=l(p + v * k, q + v * k)), dict(t="A", p=l(q + v * k, q - u * k, q - v * k))]


def _specks(raws, px):
    """Bits of shadow right beside a real cutout are not cutouts."""
    if len(raws) < 6:
        return raws
    P = np.array([Polygon(r).buffer(0) for r in raws], dtype=object)
    a = shapely.area(P)
    tiny = a < .06 * np.median(a)
    if not tiny.any():
        return raws
    tree = shapely.STRtree(P[~tiny])
    return [r for r, p, t in zip(raws, P, tiny) if not (t and len(tree.query(p, predicate="dwithin", distance=4 * px)))]


def _alike(raws, px):
    """Cutouts of a repeating pattern are cut from one drawing. Where many are nearly the same, use their
    average shape for all of them, so a shadow or a reflection on one does not change it."""
    if len(raws) < 12:
        return raws
    raws = [np.asarray(r, float) for r in raws]
    lo, hi = np.array([r.min(0) for r in raws]), np.array([r.max(0) for r in raws])
    size, mid = hi - lo, (hi + lo) / 2
    far = [np.linalg.norm(r - m, axis=1) for r, m in zip(raws, mid)]
    disc = np.array([np.ptp(np.percentile(f, [3, 97])) < max(.05 * np.median(f), .9 * px) for f in far])      # circles are fitted exactly as they are
    out, left = list(raws), set(np.nonzero((size.max(1) > 9 * px) & ~disc)[0])
    order = sorted(left, key=lambda i: -size[i].prod())
    while order:
        i = order[0]
        near = [j for j in order if np.abs(size[j] - size[i]).max() < max(2.2 * px, .05 * size[i].max())]
        q = 4 if size[i].max() < 60 * px else 2               # drawing resolution, per picture pixel
        n = np.ceil((size[near].max(0) / px + 6) * q).astype(int)
        def draw(j):
            m = np.zeros((n[1], n[0]), np.uint8)
            p = (raws[j] - mid[j]) / px * q + n / 2
            cv2.fillPoly(m, [np.round(p * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
            return m
        M = {j: draw(j) for j in near}
        me = M[i].astype(bool)
        # (a difference thicker than the wobble of a traced edge is a different shape, such as a mirrored one)
        k = np.ones((int(1.7 * q),) * 2, np.uint8)
        same = [j for j in near if (x := M[i] ^ M[j]).sum() < .3 * me.sum() and not cv2.erode(x, k).any()]
        if len(same) >= 5:
            avg = np.mean([M[j] for j in same], 0)
            c = max(find_contours(np.pad(avg, 2), .5), key=len)[:, ::-1] - 2
            # drawing a filled shape includes its border pixels: take that half pixel off again
            c = np.asarray(_main(Polygon(c).buffer(-.5, join_style="mitre")).exterior.coords)
            for j in same:
                out[j] = (c - n / 2) / q * px + mid[j]
        done = set(same) if len(same) >= 5 else {i}
        order = [j for j in order if j not in done]
    return out


def _rounded(a, px):
    """An upright rectangle with rounded corners as four lines and four true arcs, when the outline is one."""
    x0, y0, x1, y1 = a.bounds
    w, h = x1 - x0, y1 - y0
    r = np.sqrt(max(w * h - a.area, 0) / (4 - np.pi))
    if not 3 * px < r <= min(w, h) / 2 + px:
        return None
    r = min(r, min(w, h) / 2)
    g = shapely.box(x0 + r, y0 + r, x1 - r, y1 - r).buffer(r, quad_segs=32)
    if g.symmetric_difference(a).area > .45 * px * a.length:
        return None
    k = r * (1 - np.sqrt(.5))
    q = [((x0 + r, y0), (x1 - r, y0)), ((x1 - r, y0), (x1 - k, y0 + k), (x1, y0 + r)), ((x1, y0 + r), (x1, y1 - r)),
         ((x1, y1 - r), (x1 - k, y1 - k), (x1 - r, y1)), ((x1 - r, y1), (x0 + r, y1)), ((x0 + r, y1), (x0 + k, y1 - k), (x0, y1 - r)),
         ((x0, y1 - r), (x0, y0 + r)), ((x0, y0 + r), (x0 + k, y0 + k), (x0 + r, y0))]
    return [dict(t="A" if len(p) == 3 else "L", p=[[float(v) for v in u] for u in p]) for p in q
            if len(p) == 3 or np.linalg.norm(np.subtract(*p)) > .05]


def _safe_fit(raw, px, tol=None, slack=None):
    """Curve fit, but never at the cost of the shape: fall back to the traced points."""
    raw = np.asarray(raw, float)
    a = _main(Polygon(raw))
    try:
        path = fit_closed(raw, px, tol)
        b = Polygon(points(path, .3))
    except (ValueError, IndexError, np.linalg.LinAlgError):    # too few points left for a curve
        path, b = [], Polygon()
    if path and path[0]["t"] != "C" and (any(s["t"] == "S" for s in path) or len(path) > 8):
        r = _rounded(a, px)
        if r:
            return r
    share = .08 if len(path) <= 10 and all(q["t"] == "L" for q in path) else .02      # straight sides may cut off nicks
    share = slack or share
    if path and b.is_valid and a.symmetric_difference(b).area < max(share * a.area, 2.5 * px * px + .4 * px * a.length):
        return path
    q = np.asarray(a.simplify(.25 * px).exterior.coords)
    if len(q) < 4:
        q = np.asarray(a.exterior.coords)
    return [dict(t="L", p=[q[i].tolist(), q[i + 1].tolist()]) for i in range(len(q) - 1)]


def _ring(path):
    q = np.asarray(_main(Polygon(points(path, .4)).buffer(0)).simplify(.2).exterior.coords)
    return q


def _closes(outline, holes, t):
    c = dict(id="t", type="sheet", outline=outline, holes=holes, thickness=t, position=[0, 0, 0], rotation=[0, 0, 0])
    try:
        m = solids.mesh(c, {})
        return solids.closed(m)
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
        if cls == "stone_panel":
            n = sum(c["material"]["type"] == "stone" for c in comps) + 1
            sheet(f"Stone panel {n}", "panel", "Solid panels", _safe_fit(np.asarray(_main(poly.buffer(-.8 * px, join_style="mitre")).exterior.coords), px, .6 * px, .001), [], 20, "typical stone slab thickness; not visible in the picture",
                  material("stone", r["lab"]), r, z)
            return
        wood = cls == "wood_panel"
        small = poly.area < 0.004 * (x1 - x0) * sx * wall_h
        n = sum(c["category"] in ("panel", "fitting") for c in comps) + 1
        sheet(f"Fitting {n}" if small else f"{'Wood' if wood else 'Metal'} panel {n}", "fitting" if small else "panel",
              "Hardware and fittings" if small else "Solid panels", fit(poly), [], 18 if wood else 2,
              "typical board thickness" if wood else "typical sheet thickness", material("wood" if wood else "metal", r["lab"]), r, z)

    def fittings(odd, r, lab):
        for g in odd:
            n = sum(c["name"].startswith("Fitting") for c in comps) + 1
            w = min(g.bounds[2] - g.bounds[0], g.bounds[3] - g.bounds[1]), max(g.bounds[2] - g.bounds[0], g.bounds[3] - g.bounds[1])
            sheet(f"Fitting {n}", "fitting", "Hardware and fittings", _safe_fit(np.asarray(g.exterior.coords), px), [], round(w[1]) if w[1] < 200 else 6,
                  "assumed as deep as it is wide", material("metal", lab), r)

    def assembled(r):
        """Bent rings, or plates carried by rods, instead of one flat frame. True when it applied."""
        ch = kids[r["id"]]
        poly = to_poly(r)
        solid = _main(poly.difference(unary_union([to_poly(c) for c in ch])) if ch else poly)
        dec = lambda g: _try(M.decompose, g, px, None)
        lab = r["lab"]
        num = lambda s: sum(c["name"].startswith(s) for c in comps) + 1
        z = 0.0
        if r.get("parts"):
            get = lambda rod: [_main(Polygon(mm(p["outline"]))) for p in r["parts"] if p["rod"] == rod]
            P, thin = get(False), get(True)
            labs = [p["lab"] for p in r["parts"] if not p["rod"]]
            spots = [p["lab"] for p in r["parts"] if p["rod"]]
            lab = np.median(spots, axis=0) if spots else lab
            for c in ch:
                c["cls"] = "open"
        elif (a := parts.rings(solid, px)) is not None:
            found, thin = a
            found = parts.apart(found)
            holes_ = []
            for o, i in sorted(found, key=lambda q: (q[0].centroid.x, -q[0].centroid.y, -q[0].area)):
                w = (o.area - i.area) / i.exterior.length
                ring = lambda g: _safe_fit(np.asarray(g.exterior.coords), px, .8 * px, .004)
                hole = ring(i)
                holes_.append((o, _main(Polygon(points(hole, .1)))))
                sheet(f"Bent ring {num('Bent ring')}", "curved", "Curved components", ring(o), [hole], _near(w, BOX_DEPTHS),
                      "assumed as deep as it is wide; a front view does not show it", material("metal", lab), r)
            mem, odd = parts.rods(thin, [], px, dec, M.bar_of)
            for m in mem:
                m.outer = False
            if mem:
                frame(r, mem, .95, poly)
            fittings(odd, r, lab)
            for c in ch:
                p = to_poly(c)
                room = [i for _, i in holes_ if i.intersection(p).area > .9 * p.area]
                tight = min(room, key=lambda g: g.area, default=None)
                if tight is not None and p.area > .8 * tight.area:
                    guard(infill, c, tight)
                elif tight is not None:
                    c["cls"] = "open"                         # the gap between two rings
                else:
                    guard(infill, c, None)
            return True
        elif len(solid.interiors) < 4 and (a := parts.plates(solid, px)) is not None:
            P, thin, _ = a
            labs = [lab] * len(P)
        else:
            return False
        mem, odd = parts.rods(thin, P, px, dec, M.bar_of)
        if len(mem) < 2:
            return False
        for m in mem:
            m.outer = False
        r["rod_lab"] = lab
        frame(r, mem, .95, poly)
        P = [_main(p.buffer(-.7 * px, join_style="mitre")) for p in P]      # neighbours touch in the picture; the parts are separate
        for i, p in enumerate(P):
            near = [q.buffer(.5 * px) for j, q in enumerate(P) if j < i and q.distance(p) < 2 * px]
            if near:
                P[i] = _main(p.difference(unary_union(near)))
        z = max(c["section"]["depth"] for c in comps if c.get("region") == r["id"] and c["type"] == "member") / 2 + 1
        for p, q in sorted(zip(P, labs), key=lambda k: (round(k[0].centroid.x / (12 * px)), -k[0].centroid.y)):
            c = sheet(f"Plate {num('Plate')}", "panel", "Solid panels", _safe_fit(np.asarray(p.exterior.coords), px, .8 * px, .008), [], 2,
                      "typical sheet thickness", material("metal", q), r, z)
            c["estimated"]["depth_position"] = "assumed fixed to the front of the rods"
        fittings(odd, r, lab)
        for c in ch:
            if c["cls"] != "open":
                p = to_poly(c)
                if p.intersection(unary_union(P)).area < .3 * p.area and p.area > .002 * poly.area:
                    guard(infill, c, None)
        return True

    def structure(r, opening, depth):
        if r["parent"] is None and r["cls"] == "auto" and _try(assembled, r) is True:
            return
        ch = kids[r["id"]]
        poly = to_poly(r)
        solid = poly.difference(unary_union([to_poly(c) for c in ch])) if ch else poly
        want, mem, score = r["cls"], [], 0.0
        loose = [g for g in getattr(solid, "geoms", [solid]) if g.area > 12 * px * px]
        solid = _main(solid)
        if r["parent"] and len(loose) > 1 and solid.area < .8 * sum(g.area for g in loose) and want != "cnc":
            for g in loose:                                   # separate bars held by the frame around them
                b = M.bar_of(g)
                if b is None:
                    m, s = _try(M.decompose, g, px, None)
                    m = m if s > .75 else []
                else:
                    m, s = [b], .97
                for q in m:
                    q.outer = False
                mem += m
                score += s * g.area if m else 0
            mem = M.rhythm(mem, unary_union(loose), px)
            size = np.median([m.length for m in mem]) if mem else 0
            mem = [m for m in mem if m.length > max(.12 * size, 2.5 * m.w)]
            M.fit_between(mem, poly)
            score /= sum(g.area for g in loose)
        elif want != "cnc" and (want == "frame" or not M.looks_like_sheet(solid)):
            mem, score = _try(M.decompose, solid, px, None if r["parent"] else (-(x1 - x0) * sx / 2, 0.0, (x1 - x0) * sx / 2, wall_h))
            if want != "frame" and (score < .82 or len(mem) > 160):
                mem = []
            if mem and score < .95:
                notes.append(f"The frame matches its traced outline by {score:.0%}. Check it with the picture overlay.")
        if mem:
            frame(r, mem, score, poly)
            u = unary_union([m.shape(.08) for m in mem]).buffer(.02).buffer(-.02)
            opens = [Polygon(h) for g in getattr(u, "geoms", [u]) for h in g.interiors]
            if r["reason"] == "straight outer frame":         # what it holds ends exactly at its inner faces
                room = max(opens, key=lambda o: o.area, default=None)
                for c in [*ch, *[g for c in ch for g in kids[c["id"]]]]:
                    p = to_poly(c)
                    if room is not None and p.intersection(room).area > .8 * p.area:
                        polys[c["id"]] = _main(p.intersection(room))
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
        cut = [c for c in cut if to_poly(c).area > 1.5 * px * px]
        if r["parent"] and opening is None:                   # cutouts that run into the frame around are notches in the edge
            edge = [c for c in cut if to_poly(c).distance(poly.exterior) < 1.2 * px]
            if edge:
                poly = _main(poly.difference(unary_union([to_poly(c).buffer(1.3 * px, join_style="mitre") for c in edge]).difference(
                    poly.buffer(-1.3 * px).difference(unary_union([to_poly(c) for c in edge])))))
                cut = [c for c in cut if c not in edge]
            notched = np.asarray(poly.exterior.coords)
        else:
            notched = None
        raws = _alike(_specks([mm(c["outline"]) for c in cut], px), px)
        slots = [_slot(q, px) for q in raws]
        if sum(s is not None for s in slots) < .5 * len(slots):
            slots = [None] * len(slots)
        holes = [s or _safe_fit(q, px) for s, q in zip(slots, raws)]
        out = _safe_fit(np.asarray(opening.exterior.coords), 1.0, .12) if opening is not None else (_safe_fit(mm(r["outline"]), px) if notched is None else _safe_fit(notched, px, .6 * px, .001))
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
        holes = _separate(holes, raws, out, px)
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
            lab = r["rod_lab"] if r.get("rod_lab") is not None else _colour(L, pxp, r["lab"])      # a rod behind plates shows their colour, not its own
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
        if r["kind"] == "cell" and r["cls"] == "metal_panel" and _try(assembled, r) is True:
            continue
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
