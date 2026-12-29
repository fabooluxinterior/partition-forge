"""Project files and the analyse / generate / export steps, shared by the desktop server and the web version."""
import json
import os
import threading
import time
from pathlib import Path
import cv2
import numpy as np
from . import reconstruct
from .cad import solids, validate
from .export import files
from .imaging import normalize as N
from .vision import analyse

ROOT = Path(os.environ.get("P2S_ROOT", Path(__file__).resolve().parents[2]))
DATA = ROOT / "data" / "projects"
DATA.mkdir(parents=True, exist_ok=True)
cad = threading.RLock()
_lab = {}                                                     # last measured picture, so Generate does not repeat it
FAST = [cv2.IMWRITE_PNG_COMPRESSION, 1]


class Fail(Exception):
    """An error worth showing to the user as is."""


def read(p, default=None):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


def clean(o):
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, np.ndarray): return clean(o.tolist())
    if isinstance(o, np.generic): return o.item()
    return o


def write(p, o):
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(clean(o)), encoding="utf-8")
    t.replace(p)


def pack(c, by):
    m = solids.mesh(c, by)
    return dict(v=np.round(m["v"], 3).ravel().tolist(), t=m["t"].ravel().tolist(),
                e=[np.round(e, 3).ravel().tolist() for e in m["edges"]],
                size=(m["hi"] - m["lo"]).tolist(), volume=m["volume"])


def meshes(model, ids=None):
    by = {c["id"]: c for c in model["components"]}
    out = {}
    with cad:
        for c in model["components"]:
            if ids is None or c["id"] in ids:
                try:
                    out[c["id"]] = pack(c, by)
                except Exception as e:
                    out[c["id"]] = dict(error=f"{c['name']} cannot be built with these values. {_plain(e)}")
    return out


def _plain(e):
    s = str(e).strip()
    return s if s and len(s) < 120 and "Standard_" not in s and "BRep" not in s else "Undo, or try a smaller change."


def decode(raw):
    im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    if im is None:
        return None
    if im.dtype != np.uint8:
        im = (im / (65535 if im.dtype == np.uint16 else max(float(im.max()), 1e-6)) * 255).astype(np.uint8)
    if im.ndim == 2:
        return cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    if im.shape[2] == 4:                                      # transparent PNG: show it on white
        a = im[..., 3:].astype(np.float32) / 255
        return (im[..., :3] * a + 255 * (1 - a)).astype(np.uint8)
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)     # honours phone rotation


def _analyse(step, pid):
    d = DATA / pid
    s = read(d / "settings.json", {})
    an, ar = analyse.run(cv2.imread(str(d / "original.png")), step, **s)
    for k in ("work", "gray", "edges"):
        cv2.imwrite(str(d / f"{k}.png"), ar[k], FAST)
    cv2.imwrite(str(d / "mask.png"), ar["mask"].astype(np.uint8) * 255, FAST)
    _lab.clear()
    _lab[pid] = ar["L"]
    an["stamp"] = time.time()
    write(d / "analysis.json", an)
    (d / "model.json").unlink(missing_ok=True)
    (d / "report.json").unlink(missing_ok=True)
    return clean(an)


def set_classes(d, classes):
    an = read(d / "analysis.json")
    ok = {"open", "glass", "fluted_glass", "metal_panel", "wood_panel", "stone_panel", "frame", "cnc", "auto", "ignore"}
    for r in an["regions"]:
        k = classes.get(r["id"])
        if k in ok and k != r["cls"]:
            r.update(cls=k, confidence=1.0, reason="set by you")
    write(d / "analysis.json", an)
    return an


def _generate(step, pid, w, h):
    d = DATA / pid
    an = read(d / "analysis.json")
    if not an:
        raise Fail("Analyse the picture first.")
    L = _lab.get(pid)
    if L is None:
        L = _lab[pid] = N.lab(N.denoise(cv2.imread(str(d / "work.png"))))
    with cad:
        model = clean(reconstruct.build(an, L, w, h, step))
        if not model["components"]:
            raise Fail("Nothing solid was found to build. Check the region types on the picture.")
        rep = clean(validate.run(model, an, step))
    step("Preparing the 3D view", .95)
    model["dimensions"] = dict(width=w, height=h)
    write(d / "model.json", model)
    write(d / "report.json", rep)
    touch(d)
    return dict(model=model, report=rep, meshes=meshes(model))


def touch(d):
    m = read(d / "meta.json")
    m["updated"] = time.time()
    write(d / "meta.json", m)


TYPES = dict(glb="model/gltf-binary", obj="application/zip", stl="model/stl", step="application/step",
             dxf="application/dxf", p2s="application/json", skp="application/vnd.sketchup.skp")


def export_file(model, fmt, stem, out):
    with cad:
        if fmt in ("step", "dxf"):
            getattr(files, fmt)(model, out)
        else:
            out.write_bytes(dict(glb=lambda: files.glb(model), stl=lambda: files.stl(model),
                                 obj=lambda: files.obj_zip(model, stem), p2s=lambda: files.p2s(model, stem))[fmt]())
