"""Measures reconstructions against the known true sizes of the sample partitions, then re-reads every export."""
import json, math, subprocess, sys
from pathlib import Path
import cv2, ezdxf, numpy as np, pytest, trimesh
from shapely.geometry import Polygon, Point

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "backend/tests")]
from p2s import reconstruct                                    # noqa: E402
from p2s.cad import validate, solids                           # noqa: E402
from p2s.export import files                                   # noqa: E402
from p2s.imaging import normalize as N                         # noqa: E402
from p2s.vision import analyse                                 # noqa: E402
from p2s.vision.curves import points                           # noqa: E402

TRUTH = json.loads((ROOT / "samples/truth.json").read_text())
_done = {}


def build(name, **size):
    k = (name, *size.items())
    if k not in _done:
        an, ar = analyse.run(cv2.imread(str(ROOT / f"samples/{name}.jpg")), use_ai=False)
        m = reconstruct.build(an, N.lab(N.denoise(ar["work"])), **size)
        _done[k] = m, validate.run(m, an), an
    return _done[k]


def cat(m, c): return [x for x in m["components"] if x["category"] == c]


@pytest.mark.parametrize("name", ["metal_partition", "glass_partition", "cnc_partition", "metal_partition_angled"])
def test_valid_and_true_to_picture(name):
    m, r, _ = build(name, height=2400)
    assert r["watertight"] == r["solids"] == len(m["components"])
    assert not r["issues"], r["issues"]
    assert r["match"]["iou"] > .99 and r["match"]["max_mm"] < 2.5


def test_metal_dimensions():
    t = TRUTH["metal_partition"]
    m, *_ = build("metal_partition", height=2400)
    assert abs(m["width"] - t["width"]) < 1.5
    assert len(cat(m, "frame")) == 4 and all(abs(c["section"]["width"] - 60) <= 1 for c in cat(m, "frame"))
    v = sorted(c["position"][0] + t["width"] / 2 for c in cat(m, "profile") if "vertical" in c["name"])
    assert np.allclose(v, t["mullion_x"], atol=1)
    ring = [c for c in m["components"] if c["path"][0]["t"] == "C"]
    assert len(ring) == 1 and abs(ring[0]["path"][0]["r"] - t["ring_radius"]) < 1


def test_angled_photo_recovers_true_shape():
    m, *_ = build("metal_partition_angled", height=2400)
    assert abs(m["width"] - 2400) < 8
    assert any(c["path"][0]["t"] == "C" for c in m["components"])


def test_glass_panes():
    t = TRUTH["glass_partition"]
    m, *_ = build("glass_partition", height=2400)
    g = cat(m, "glass")
    assert len(g) == 6
    want = sorted((x1 - x0 - 6, y1 - y0 - 6) for x0, y0, x1, y1 in t["panes"])       # 3 mm gasket each side
    got = sorted(tuple(np.ptp(points(c["outline"]), axis=0).round(1)) for c in g)
    assert np.abs(np.array(want) - np.array(got)).max() < 3


def test_cnc_pattern():
    t = TRUTH["cnc_partition"]
    m, *_ = build("cnc_partition", height=2400)
    p, = cat(m, "cnc")
    circ = [h for h in p["holes"] if h["kind"] == "circle"]
    assert len(p["holes"]) == len(t["leaves"]) + len(t["discs"]) and len(circ) == len(t["discs"])
    off = np.array([p["position"][0] + t["width"] / 2, p["position"][1]])
    assert all(abs(h["path"][0]["r"] - 42) < .8 for h in circ)
    for q in t["leaves"]:
        q = Polygon(q)
        best = max((Polygon(points(h["path"]) + off).buffer(0) for h in p["holes"] if h["kind"] == "shape"),
                   key=lambda s: s.intersection(q).area)
        assert best.intersection(q).area / best.union(q).area > .96


def test_same_photo_same_model():
    im = cv2.imread(str(ROOT / "samples/cnc_partition.jpg"))
    a, b = (analyse.run(im, use_ai=False)[0]["regions"] for _ in range(2))
    assert json.dumps(a) == json.dumps(b)


def test_drawn_region_is_built_and_matches():
    im = cv2.imread(str(ROOT / "samples/metal_partition.jpg"))
    an, ar = analyse.run(im, use_ai=False, manual=[dict(points=[[1050, 400], [1250, 400], [1250, 600], [1050, 600]], cls="metal_panel")])
    m = reconstruct.build(an, N.lab(N.denoise(ar["work"])), height=2400)
    assert len(cat(m, "panel") + cat(m, "fitting")) == 1
    assert validate.run(m, an)["match"]["iou"] > .99


def test_joints_follow_edits():
    m = json.loads(json.dumps(build("metal_partition", height=2400)[0], default=lambda a: np.asarray(a).tolist()))
    by = {c["id"]: c for c in m["components"]}
    left = next(c for c in m["components"] if c["name"] == "Left vertical profile")
    top = next(c for c in m["components"] if c["name"] == "Top horizontal profile")
    size = lambda: float(np.subtract(solids.mesh(top, by)["hi"], solids.mesh(top, by)["lo"])[0])
    a = size()
    left["section"]["width"] += 20
    assert abs(a - size() - 10) < .1


@pytest.mark.parametrize("name", ["metal_partition", "glass_partition", "cnc_partition"])
def test_exports(name, tmp_path):
    m, *_ = build(name, height=2400)
    names = {c["name"] for c in m["components"]}
    by = {c["id"]: c for c in m["components"]}
    vol = sum(solids.mesh(c, by)["volume"] for c in m["components"])
    size = sorted([m["width"], m["height"]])
    (tmp_path / "a.glb").write_bytes(files.glb(m))
    s = trimesh.load(tmp_path / "a.glb")
    assert names <= set(s.graph.nodes) and np.allclose(sorted(s.extents)[1:], np.array(size) / 1000, atol=.003)
    (tmp_path / "a.stl").write_bytes(files.stl(m))
    t = trimesh.load(tmp_path / "a.stl")
    assert abs(t.volume - vol) / vol < .005 and np.allclose(t.extents[[0, 2]], [m["width"], m["height"]], atol=2)
    import io, zipfile
    z = zipfile.ZipFile(io.BytesIO(files.obj_zip(m, "a")))
    assert z.read("a.obj").decode().count("\no ") == len(names)
    from build123d import import_step
    files.step(m, tmp_path / "a.step")
    st = import_step(tmp_path / "a.step")
    assert abs(st.volume - vol) / vol < .01
    txt = (tmp_path / "a.step").read_text()
    assert all(n in txt for n in names)
    files.dxf(m, tmp_path / "a.dxf")
    d = ezdxf.readfile(tmp_path / "a.dxf")
    assert not d.audit().has_errors
    if name == "cnc_partition":
        assert len(d.modelspace().query("CIRCLE")) == 10


@pytest.mark.parametrize("name", ["metal_partition", "glass_partition", "cnc_partition"])
def test_sketchup_converter(name, tmp_path):
    """Runs the real Ruby converter against a recorded API; compares each part's volume and place with the CAD solid."""
    m, *_ = build(name, height=2400)
    f = tmp_path / "a.p2s"
    f.write_bytes(files.p2s(m, name))
    try:
        o = subprocess.run(["ruby", str(ROOT / "backend/tests/fake_sketchup.rb"), str(f)], capture_output=True, text=True)
    except FileNotFoundError:
        pytest.skip("Ruby is not installed")
    assert o.returncode == 0, o.stderr
    r = json.loads(o.stdout)
    assert not r["open"]
    want = {p["name"]: p for p in json.loads(f.read_text())["parts"]}
    assert {p["name"] for p in r["parts"]} == set(want)
    for p in r["parts"]:
        assert abs(p["volume_mm3"] - want[p["name"]]["volume_mm3"]) / want[p["name"]]["volume_mm3"] < .01, p
        assert np.allclose(p["at_mm"], np.array(want[p["name"]]["transform"])[12:15], atol=1e-3)


import hard_images                                             # noqa: E402
HARD = hard_images.cases()


@pytest.mark.parametrize("name", list(HARD))
def test_difficult_pictures(name):
    """Uneven light, glare, blur, noise, tiny and heavily compressed pictures must all give the right parts."""
    im, openings = HARD[name]
    an, ar = analyse.run(im, use_ai=False)
    m = reconstruct.build(an, ar["L"], height=2400)
    r = validate.run(m, an)
    want = 2400 * dict(metal=1.0, glass=1.25, cnc=.5, slats=hard_images.W / hard_images.H)[name.split("_")[0]]
    assert sum(q["kind"] == "cell" for q in an["regions"]) == openings
    assert r["watertight"] == len(m["components"]) and not [i for i in r["issues"] if i["level"] == "error"]
    assert r["match"]["iou"] > .98 and abs(m["width"] - want) < max(6, 2.5 * r["match"]["px_mm"])


def test_flat_arc_is_a_line():
    from p2s.vision.curves import sample, transform
    a = [{"t": "A", "p": [[0, 0], [5, 0], [10, 0]]}]
    assert len(sample(a[0])) == 2 and transform(a, lambda q: q)[0]["t"] == "L"


@pytest.mark.parametrize("name", ["stone", "rings", "plates", "shells"])
def test_assemblies(name):
    """Different kinds of parts in one partition stay separate parts."""
    import assemblies
    an, ar = analyse.run(getattr(assemblies, name)(), use_ai=False)
    m = reconstruct.build(an, ar["L"], height=2400)
    r = validate.run(m, an)
    assert r["watertight"] == len(m["components"]) and not [i for i in r["issues"] if i["level"] == "error"]
    by = {c["id"]: c for c in m["components"]}
    for c in m["components"]:                                 # the exact CAD solid (STEP) agrees with the mesh
        if c["type"] == "sheet":
            v = solids.solid(c, by)
            assert all(q.is_valid for q in v) and abs(sum(q.volume for q in v) / solids.mesh(c, by)["volume"] - 1) < .01
    n = lambda f: sum(bool(f(c)) for c in m["components"])
    if name == "stone":
        assert n(lambda c: c["material"]["type"] == "stone") == 2 and n(lambda c: c["category"] == "frame") == 4
        assert n(lambda c: c["type"] == "member") == 11
    if name == "rings":
        assert n(lambda c: c["name"].startswith("Bent ring")) == 2 and n(lambda c: c["type"] == "member") == 3
    if name == "plates":
        assert n(lambda c: c["name"].startswith("Plate")) == 9 and n(lambda c: c["type"] == "member") == 4
    if name == "shells":
        assert n(lambda c: c["name"].startswith("Plate")) == 16 and n(lambda c: c["type"] == "member") == 6
