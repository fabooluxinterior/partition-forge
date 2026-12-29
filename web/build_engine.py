"""Collects everything the browser version needs into frontend/public-web/engine (no CDN at run time).

  python web/build_engine.py <unpacked pyodide folder>
Get the folder from github.com/pyodide/pyodide/releases (pyodide-314.0.8.tar.bz2).
"""
import hashlib, io, json, shutil, subprocess, sys, tempfile, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC, OUT = Path(sys.argv[1]), ROOT / "frontend" / "public-web" / "engine"
KEEP = ["numpy", "scipy", "opencv-python", "scikit-image", "shapely", "lazy-loader", "packaging", "pillow", "fonttools",
        "pyparsing", "typing-extensions", "networkx"]
shutil.rmtree(OUT, ignore_errors=True)
(OUT / "py").mkdir(parents=True)
for f in ("pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "python_stdlib.zip"):
    shutil.copy(SRC / f, OUT / "py" / f)
lock = json.loads((SRC / "pyodide-lock.json").read_text())
norm = lambda n: n.lower().replace("_", "-")
pk = {norm(k): (k, v) for k, v in lock["packages"].items()}
new, todo = {}, list(KEEP)
while todo:
    k, v = pk[norm(todo.pop())]
    if k in new:
        continue
    v = dict(v)
    v["depends"] = [d for d in v["depends"] if norm(d) in {norm(x) for x in KEEP} or pk[norm(d)][1].get("package_type") not in ("package", None)]
    todo += v["depends"]
    new[k] = v
    shutil.copy(SRC / v["file_name"], OUT / "py" / v["file_name"])
lock["packages"] = new
(OUT / "py" / "pyodide-lock.json").write_text(json.dumps(lock))

b = io.BytesIO()
with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted((ROOT / "backend" / "p2s").rglob("*.py")):
        if f.name not in ("main.py", "skp.py") and "ai" not in f.parts[-2:-1]:
            z.write(f, "p2s/" + f.relative_to(ROOT / "backend" / "p2s").as_posix())
    z.writestr("p2s/ai/__init__.py", "")
    z.writestr("p2s/ai/models.py", "def available(name): return False\ndef status(): return dict(device='browser')\n")
    for f in (ROOT / "web" / "python").glob("*.py"):
        z.write(f, f.name)
    with tempfile.TemporaryDirectory() as t:                  # pure-Python wheels
        subprocess.run([sys.executable, "-m", "pip", "download", "-q", "--no-deps", "-d", t, "trimesh==5.2.6", "ezdxf==1.4.5"], check=True)
        for w in Path(t).glob("*.whl"):
            with zipfile.ZipFile(w) as q:
                for n in q.namelist():
                    if not n.endswith((".so", ".pyd", ".pyx", ".c", ".cpp", "/")) and "addons/browser" not in n:
                        z.writestr(n, q.read(n))
(OUT / "app.zip").write_bytes(b.getvalue())
subprocess.run(["node", str(ROOT / "web" / "pack.mjs")], check=True)      # one small precompiled bundle instead of the wheels
r = io.BytesIO()
with zipfile.ZipFile(r, "w", zipfile.ZIP_DEFLATED) as z:
    d = ROOT / "sketchup_extension"
    for f in sorted(d.rglob("*.rb")):
        z.write(f, f.relative_to(d).as_posix())
(OUT / "partition_forge.rbz").write_bytes(r.getvalue())
shutil.copytree(ROOT / "samples", ROOT / "frontend" / "public-web" / "samples", dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.py", "*.json", "__pycache__"))
files = [f for f in OUT.rglob("*") if f.is_file() and f.name != "manifest.json"]
h = hashlib.sha256()
for f in sorted(files):
    h.update(f.read_bytes())
(OUT / "manifest.json").write_text(json.dumps(dict(version=h.hexdigest()[:12], files={f.relative_to(OUT).as_posix(): f.stat().st_size for f in files})))
print("engine", round(sum(f.stat().st_size for f in files) / 1e6, 1), "MB")
