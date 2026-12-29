"""Partition Forge server. Runs on this computer only; no cloud calls."""
import re
import shutil
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from . import service
from .ai import models as ai
from .cad import validate
from .export import files, skp
from .service import DATA, ROOT, TYPES, Fail, _analyse, _generate, cad, clean, decode, meshes, read, touch, write

MAX_BYTES = 40 * 1024 * 1024
app = FastAPI(title="Partition Forge")
pool = ThreadPoolExecutor(1)                                  # one heavy job at a time (shared GPU / CAD kernel)
jobs = {}


# -------------------------------------------------------------------- jobs ---

def start(fn, *a):
    j = uuid.uuid4().hex
    jobs[j] = dict(id=j, state="queued", stage="Waiting", progress=0.0, error=None, result=None, t=time.time())
    for k in [k for k, v in jobs.items() if time.time() - v["t"] > 3600]:
        jobs.pop(k, None)

    def step(stage, p):
        jobs[j].update(stage=stage, progress=float(p))

    def run():
        jobs[j]["state"] = "running"
        try:
            jobs[j]["result"] = fn(step, *a)
            jobs[j].update(state="done", stage="Done", progress=1.0)
        except (Fail, ValueError, RuntimeError) as e:
            traceback.print_exc()
            jobs[j].update(state="failed", error=str(e))
        except Exception as e:
            traceback.print_exc()
            jobs[j].update(state="failed", error=f"Something went wrong at '{jobs[j]['stage']}' ({type(e).__name__}). "
                                                 "Try moving the corner points, or a sharper picture.")
    pool.submit(run)
    return dict(job=j)


@app.get("/api/jobs/{j}")
def job(j: str):
    if j not in jobs:
        raise HTTPException(404, "This job is no longer known. Start it again.")
    return jobs[j]


# ---------------------------------------------------------------- projects ---

def folder(pid):
    if not re.fullmatch(r"[0-9a-f]{12}", pid) or not (DATA / pid / "meta.json").exists():
        raise HTTPException(404, "Project not found")
    return DATA / pid


@app.get("/api/system")
def system():
    return dict(sketchup=skp.find_sketchup(), ai=ai.status())


@app.get("/api/projects")
def projects():
    out = [read(d / "meta.json") for d in DATA.iterdir() if (d / "meta.json").exists()]
    return sorted(out, key=lambda m: -m["updated"])


@app.post("/api/projects")
async def create(file: UploadFile = File(None), sample: str = Form(None)):
    if sample:
        p = ROOT / "samples" / f"{sample}.jpg"
        if sample not in {f.stem for f in (ROOT / "samples").glob("*.jpg")}:
            raise HTTPException(404, "Sample not found")
        raw, name = p.read_bytes(), sample.replace("_", " ").capitalize()
    elif file:
        if Path(file.filename or "").suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
            raise HTTPException(415, "Use a PNG, JPG or WEBP picture.")
        raw, name = await file.read(MAX_BYTES + 1), Path(file.filename).stem
    else:
        raise HTTPException(400, "Choose a picture first.")
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "The picture is larger than 40 MB.")
    im = decode(raw)
    if im is None:
        raise HTTPException(415, "This file could not be read as a picture.")
    pid = uuid.uuid4().hex[:12]
    d = DATA / pid
    d.mkdir()
    cv2.imwrite(str(d / "original.png"), im, [16, 1])
    write(d / "meta.json", dict(id=pid, name=name[:80], created=time.time(), updated=time.time()))
    write(d / "settings.json", {})
    return dict(id=pid, name=name, **start(_analyse, pid))


class Settings(BaseModel):
    quad: list[list[float]] | None = None
    straighten: str = "auto"
    full_image: bool = False
    aspect: float | None = Field(None, gt=.05, lt=20)
    classes: dict[str, str] = {}
    manual: list[dict] = []


@app.post("/api/projects/{pid}/analyse")
def analyse_again(pid: str, s: Settings):
    write(folder(pid) / "settings.json", s.model_dump())
    return start(_analyse, pid)


class Regions(BaseModel):
    classes: dict[str, str]


@app.put("/api/projects/{pid}/regions")
def regions(pid: str, s: Regions):
    """Correct what a region is, without re-running detection."""
    d = folder(pid)
    return service.set_classes(d, s.classes)


class Size(BaseModel):
    width: float | None = Field(None, gt=50, lt=30000)
    height: float | None = Field(None, gt=50, lt=30000)


@app.post("/api/projects/{pid}/generate")
def generate(pid: str, s: Size):
    folder(pid)
    return start(_generate, pid, s.width, s.height)


@app.get("/api/projects/{pid}")
def project(pid: str):
    d = folder(pid)
    m = read(d / "model.json")
    return dict(**read(d / "meta.json"), settings=read(d / "settings.json", {}), analysis=read(d / "analysis.json"),
                model=m, report=read(d / "report.json"), meshes=meshes(m) if m else None)


@app.delete("/api/projects/{pid}")
def remove(pid: str):
    shutil.rmtree(folder(pid))
    return dict(ok=True)


@app.get("/api/projects/{pid}/image/{kind}")
def image(pid: str, kind: str):
    if kind not in ("original", "work", "gray", "edges", "mask"):
        raise HTTPException(404)
    p = folder(pid) / f"{kind}.png"
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, headers={"Cache-Control": "no-cache"})


class Model(BaseModel):
    model: dict
    name: str | None = None
    ids: list[str] | None = None


@app.put("/api/projects/{pid}/model")
def save(pid: str, b: Model):
    d = folder(pid)
    write(d / "model.json", b.model)
    if b.name:
        m = read(d / "meta.json")
        m["name"] = b.name[:80]
        write(d / "meta.json", m)
    touch(d)
    return dict(ok=True)


@app.post("/api/mesh")
def mesh(b: Model):
    return meshes(b.model, set(b.ids) if b.ids is not None else None)


@app.post("/api/projects/{pid}/validate")
def check(pid: str, b: Model):
    an = read(folder(pid) / "analysis.json")

    def run(step):
        with cad:
            r = clean(validate.run(b.model, an, step))
        write(DATA / pid / "report.json", r)
        return r
    return start(run)


# ------------------------------------------------------------------ export ---

def _stem(pid, name=None):
    s = re.sub(r"[^\w .-]+", "", name or read(folder(pid) / "meta.json")["name"]).strip(" .") or "partition"
    return re.sub(r"\s+", "_", s)


@app.post("/api/projects/{pid}/export/{fmt}")
def export(pid: str, fmt: str, b: Model):
    d = folder(pid)
    if fmt not in TYPES:
        raise HTTPException(404, "Unknown format")
    stem = _stem(pid, b.name)

    def run(step):
        out = d / ("export." + ("zip" if fmt == "obj" else fmt))
        extra = {}
        if fmt == "skp":
            made, extra = skp.convert(b.model, stem, d, step)
            shutil.copy(made, out)
        else:
            step(f"Writing {fmt.upper()}", .3)
            service.export_file(b.model, fmt, stem, out)
        return dict(url=f"/api/projects/{pid}/download/{fmt}?name={stem}", bytes=out.stat().st_size, **extra)
    return start(run)


@app.get("/api/projects/{pid}/download/{fmt}")
def download(pid: str, fmt: str, name: str = "partition"):
    if fmt not in TYPES:
        raise HTTPException(404)
    ext = "zip" if fmt == "obj" else fmt
    p = folder(pid) / f"export.{ext}"
    if not p.exists():
        raise HTTPException(404, "Export it again first.")
    return FileResponse(p, media_type=TYPES[fmt], filename=f"{re.sub(r'[^A-Za-z0-9 ._-]', '', name) or 'partition'}.{ext}")


@app.get("/api/extension")
def extension():
    return Response(files.extension_rbz(), media_type="application/octet-stream",
                    headers={"Content-Disposition": 'attachment; filename="partition_forge.rbz"'})


@app.get("/api/samples/{name}")
def sample(name: str):
    if name not in {f.name for f in (ROOT / "samples").glob("*.jpg")}:
        raise HTTPException(404)
    return FileResponse(ROOT / "samples" / name)


DIST = ROOT / "frontend" / "dist"
if DIST.is_dir():
    app.mount("/", StaticFiles(directory=DIST, html=True))
