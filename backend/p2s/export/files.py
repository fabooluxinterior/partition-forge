"""GLB, OBJ, STL, STEP, DXF and the SketchUp exchange file. Each part stays a separate named object."""
import io
import json
import sys
import zipfile
from pathlib import Path
import numpy as np
from ..cad import solids as S
from ..cad.validate import _rot
from ..vision.curves import sample, circle3

# model axes (y up, z to viewer) -> CAD axes (z up, front faces -y)
ZUP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
ROOT = Path(__file__).resolve().parents[3]


def _parts(model, hidden=False):
    by = {c["id"]: c for c in model["components"]}
    seen = {}
    for c in model["components"]:
        if not hidden and not c.get("visible", True):
            continue
        n = seen[c["name"]] = seen.get(c["name"], 0) + 1
        yield c, (c["name"] if n == 1 else f"{c['name']} ({n})"), S.mesh(c, by, .15, .12), by


def _world(c, m):
    return m["v"] @ _rot(c["rotation"]).T + c["position"]


def _rgb(c):
    h = c["material"]["color"].lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)]


def glb(model):
    import trimesh
    from trimesh.visual.material import PBRMaterial
    from trimesh.visual import TextureVisuals
    sc = trimesh.Scene()
    sc.graph.update(frame_to="Partition", frame_from=sc.graph.base_frame)
    groups = set()
    for c, name, m, _ in _parts(model):
        g = c["group"]
        if g not in groups:
            sc.graph.update(frame_to=g, frame_from="Partition")
            groups.add(g)
        t = trimesh.Trimesh(m["v"] / 1000, m["t"], process=False)
        t = trimesh.graph.smooth_shade(t, angle=np.radians(30))
        a = c["material"].get("opacity", 1)
        lin = [(v / 255) ** 2.2 for v in _rgb(c)]
        metal = c["material"]["type"] == "metal"
        t.visual = TextureVisuals(material=PBRMaterial(name=c["material"]["name"], baseColorFactor=[*lin, a],
                                                       metallicFactor=.75 if metal else 0, roughnessFactor=.45 if metal else .15 if a < 1 else .7,
                                                       alphaMode="BLEND" if a < 1 else "OPAQUE", doubleSided=False))
        T = np.eye(4)
        T[:3, :3] = _rot(c["rotation"])
        T[:3, 3] = np.array(c["position"]) / 1000
        sc.add_geometry(t, node_name=name, geom_name=name, parent_node_name=g, transform=T)
    return sc.export(file_type="glb")


def obj_zip(model, stem):
    o, mt, n, mats = ["# Partition Forge, units: millimetres, Z up", f"mtllib {stem}.mtl"], [], 1, {}
    for c, name, m, _ in _parts(model):
        key = (c["material"]["name"], c["material"]["color"])
        if key not in mats:
            mats[key] = f"mat_{len(mats) + 1}"
            r = [v / 255 for v in _rgb(c)]
            mt += [f"newmtl {mats[key]}", "# " + key[0], "Kd %.4f %.4f %.4f" % tuple(r), f"d {c['material'].get('opacity', 1)}", ""]
        o += [f"o {name.replace(' ', '_')}", f"g {c['group'].replace(' ', '_')}", f"usemtl {mats[key]}"]
        v = _world(c, m) @ ZUP.T
        o += ["v %.4f %.4f %.4f" % tuple(p) for p in v]
        o += ["f %d %d %d" % tuple(t + n) for t in m["t"]]
        n += len(v)
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{stem}.obj", "\n".join(o))
        z.writestr(f"{stem}.mtl", "\n".join(mt))
    return b.getvalue()


def stl(model):
    import trimesh
    ts = [trimesh.Trimesh(_world(c, m) @ ZUP.T, m["t"], process=False) for c, _, m, _ in _parts(model)]
    return trimesh.util.concatenate(ts).export(file_type="stl")


def step(model, path):
    if sys.platform == "emscripten":                          # browser: written by the same kernel in JavaScript
        from pyodide.ffi import to_js
        from js import Object
        import occ_kernel
        keep, parts = [], []
        for c, name, _, by in _parts(model):
            from build123d import Location
            ss = [q.moved(Location((0, 0, 0), (90, 0, 0)) * S.loc(c)) for q in S.solid(c, by)]
            keep += ss
            parts.append(dict(h=[q.h for q in ss], name=name, color=c["material"]["color"], alpha=c["material"].get("opacity", 1)))
        path.write_bytes(occ_kernel.step(to_js(parts, dict_converter=Object.fromEntries)).to_bytes())
        return
    from build123d import Compound, export_step, Color, Location
    groups = {}
    for c, name, _, by in _parts(model):
        ss = [q.moved(Location((0, 0, 0), (90, 0, 0)) * S.loc(c)) for q in S.solid(c, by)]
        a = ss[0] if len(ss) == 1 else Compound(children=ss)
        a.label = name
        a.color = Color(*[v / 255 for v in _rgb(c)], c["material"].get("opacity", 1))
        groups.setdefault(c["group"], []).append(a)
    kids = []
    for g, parts in groups.items():
        k = Compound(children=parts)
        k.label = g
        kids.append(k)
    top = Compound(children=kids)
    top.label = "Partition"
    export_step(top, str(path))


def dxf(model, path):
    """1:1 front elevation in mm with true arcs and circles, one layer per category. For CNC and shop drawings."""
    import ezdxf
    d = ezdxf.new("R2010", setup=True)
    d.units = 4
    sp = d.modelspace()
    colour = dict(frame=7, profile=7, curved=3, glass=4, cnc=1, panel=2, gasket=8, fitting=6)
    for c, name, m, by in _parts(model):
        lay = c["category"].upper()
        if lay not in d.layers:
            d.layers.add(lay, color=colour.get(c["category"], 7))
        A = dict(layer=lay)
        if c["type"] == "sheet" and not any(c["rotation"]):
            for path_ in [c["outline"], *[h["path"] for h in c["holes"]]]:
                for p in path_:
                    off = np.array(c["position"][:2])
                    if p["t"] == "C":
                        sp.add_circle(off + p["c"], p["r"], dxfattribs=A)
                    elif p["t"] == "L":
                        sp.add_line(off + p["p"][0], off + p["p"][1], dxfattribs=A)
                    elif p["t"] == "A":
                        q = [off + x for x in p["p"]]
                        o, r = circle3(*q)
                        a = [np.degrees(np.arctan2(*(x - o)[::-1])) for x in q]
                        ccw = (a[1] - a[0]) % 360 < (a[2] - a[0]) % 360
                        sp.add_arc(o, r, *((a[0], a[2]) if ccw else (a[2], a[0])), dxfattribs=A)
                    else:
                        sp.add_spline([(*(off + x), 0) for x in p["p"]], dxfattribs=A)
        else:                                                 # built outline, joints included
            from ..cad.validate import footprint
            g = footprint(c, by)
            for q in getattr(g, "geoms", [g]):
                for ring in [q.exterior, *q.interiors]:
                    sp.add_lwpolyline(list(ring.simplify(.03).coords)[:-1], close=True, dxfattribs=A)
    lo = np.min([(_world(c, m)).min(0) for c, _, m, _ in _parts(model)], 0)
    hi = np.max([(_world(c, m)).max(0) for c, _, m, _ in _parts(model)], 0)
    d.layers.add("DIMENSIONS", color=30)
    st = dict(dimtxt=45, dimasz=30, dimexe=20, dimexo=20, dimdec=0, dimtad=1, dimclrt=30)
    k = dict(override=st, dxfattribs=dict(layer="DIMENSIONS"))
    sp.add_linear_dim(base=(0, lo[1] - 200), p1=lo[:2], p2=(hi[0], lo[1]), **k).render()
    sp.add_linear_dim(base=(lo[0] - 200, 0), p1=lo[:2], p2=(lo[0], hi[1]), angle=90, **k).render()
    d.saveas(path)


def _loop(path):
    """Curves stay grouped, so SketchUp draws real arcs/curves instead of loose segments."""
    out = []
    for p in path:
        out.append(dict(kind={"L": "line", "A": "arc", "C": "circle", "S": "curve"}[p["t"]],
                        pts=np.round(sample(p, .12), 5).tolist(), **({"c": p["c"], "r": p["r"]} if p["t"] == "C" else {})))
    return out


def sketchup_data(model, name):
    """Neutral description the SketchUp extension turns into native groups and faces."""
    import trimesh
    parts = []
    for c, nm, m, _ in _parts(model, hidden=True):
        T = np.eye(4)
        T[:3, :3] = ZUP @ _rot(c["rotation"])
        T[:3, 3] = ZUP @ np.array(c["position"])
        p = dict(name=nm, group=c["group"], category=c["category"], visible=bool(c.get("visible", True)),
                 material=dict(name=f"{c['material']['name']} {c['material']['color']}", rgb=_rgb(c), alpha=c["material"].get("opacity", 1)),
                 transform=np.round(T.T.ravel(), 9).tolist(),        # column-major, as Geom::Transformation wants
                 volume_mm3=m["volume"], estimated=c.get("estimated", {}))
        t = trimesh.Trimesh(np.round(m["v"], 4), m["t"], process=True)
        t.update_faces(t.nondegenerate_faces())
        p["mesh"] = dict(v=np.round(t.vertices, 4).tolist(), t=t.faces.tolist())
        if c["type"] == "sheet":
            p["sheet"] = dict(outline=_loop(c["outline"]), holes=[_loop(h["path"]) for h in c["holes"]], thickness=c["thickness"])
        parts.append(p)
    return dict(format="partition-forge", version=1, units="mm", name=name, width=model["width"], height=model["height"], parts=parts)


def p2s(model, name):
    return json.dumps(sketchup_data(model, name)).encode()


def extension_rbz():
    b = io.BytesIO()
    d = ROOT / "sketchup_extension"
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(d.rglob("*.rb")):
            z.write(f, f.relative_to(d).as_posix())
    return b.getvalue()
