"""Browser version of the server: same steps, called from the worker instead of over HTTP."""
import json
import re
import shutil
import time
import uuid
from pathlib import Path
from p2s import service as S
from p2s.cad import validate


def warm():
    """Load what the export step needs while the user is still choosing a picture."""
    import scipy.interpolate                                  # noqa: F401
    import trimesh                                            # noqa: F401
    import ezdxf                                              # noqa: F401


def _step(js):
    return (lambda stage, p: js(stage, float(p))) if js else (lambda *a: None)


def _dir(pid):
    if not re.fullmatch(r"[0-9a-f]{12}", pid) or not (S.DATA / pid / "meta.json").exists():
        raise S.Fail("Project not found")
    return S.DATA / pid


def create(name, raw):
    if len(raw) > 40 * 1024 * 1024:
        raise S.Fail("The picture is larger than 40 MB.")
    im = S.decode(bytes(raw))
    if im is None:
        raise S.Fail("This file could not be read as a picture.")
    pid = uuid.uuid4().hex[:12]
    d = S.DATA / pid
    d.mkdir(parents=True)
    S.cv2.imwrite(str(d / "original.png"), im, [16, 1])
    S.write(d / "meta.json", dict(id=pid, name=name[:80], created=time.time(), updated=time.time()))
    S.write(d / "settings.json", {})
    return dict(id=pid, name=name[:80])


def call(op, pid, body, js=None):
    b, step = json.loads(body) if body else {}, _step(js)
    if op == "projects":
        r = sorted((S.read(d / "meta.json") for d in S.DATA.iterdir() if (d / "meta.json").exists()), key=lambda m: -m["updated"])
    elif op == "mesh":
        r = S.meshes(b["model"], set(b["ids"]) if b.get("ids") is not None else None)
    else:
        d = _dir(pid)
        if op == "analyse":
            if b:
                S.write(d / "settings.json", b)
            r = S._analyse(step, pid)
        elif op == "generate":
            r = S._generate(step, pid, b.get("width"), b.get("height"))
        elif op == "validate":
            r = S.clean(validate.run(b["model"], S.read(d / "analysis.json"), step))
            S.write(d / "report.json", r)
        elif op == "regions":
            r = S.set_classes(d, b["classes"])
        elif op == "save":
            S.write(d / "model.json", b["model"])
            if b.get("name"):
                S.write(d / "meta.json", {**S.read(d / "meta.json"), "name": b["name"][:80]})
            S.touch(d)
            r = dict(ok=True)
        elif op == "open":
            m = S.read(d / "model.json")
            r = dict(**S.read(d / "meta.json"), settings=S.read(d / "settings.json", {}), analysis=S.read(d / "analysis.json"),
                     model=m, report=S.read(d / "report.json"), meshes=S.meshes(m) if m else None)
        elif op == "delete":
            shutil.rmtree(d)
            r = dict(ok=True)
        else:
            raise S.Fail("Unknown request")
    return json.dumps(S.clean(r))


def image(pid, kind):
    p = _dir(pid) / f"{kind}.png"
    return p.read_bytes() if p.exists() else None


def export(fmt, body, js):
    b = json.loads(body)
    if fmt not in S.TYPES:
        raise S.Fail("Unknown format")
    _step(js)(f"Writing {fmt.upper()}", .4)
    stem = re.sub(r"\s+", "_", re.sub(r"[^\w .-]+", "", b.get("name") or "").strip(" .")) or "partition"
    out = Path("/tmp") / f"export.{fmt}"
    S.export_file(b["model"], fmt, stem, out)
    return [f"{stem}.{'zip' if fmt == 'obj' else fmt}", out.read_bytes()]


def message(e):
    if isinstance(e, (S.Fail, ValueError, RuntimeError)) and "wasm" not in str(e).lower():
        return str(e)
    return f"This step did not work ({type(e).__name__}). Try moving the corner points, or a sharper picture."


def safe(fn, *a):
    """Errors come back as plain text, not as a Python trace."""
    try:
        return ["ok", fn(*a)]
    except Exception as e:
        import traceback
        traceback.print_exc()
        return ["error", message(e)]
