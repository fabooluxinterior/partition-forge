"""Native .skp: only SketchUp itself can write one, so the installed copy does the saving.

The app starts SketchUp with a small Ruby script. It draws native groups and faces, saves
the .skp and closes. Without SketchUp on this PC the .p2s file plus the extension do the same by hand.
"""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from . import files


def find_sketchup():
    e = os.environ.get("SKETCHUP_EXE")
    if e and Path(e).exists():
        return e
    c = []
    if sys.platform == "win32":
        for v in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)"):
            r = Path(os.environ.get(v, "C:/Program Files")) / "SketchUp"
            c += [*r.glob("SketchUp 20*/SketchUp.exe"), *r.glob("SketchUp 20*/SketchUp/SketchUp.exe")]
    elif sys.platform == "darwin":
        c = list(Path("/Applications").glob("SketchUp 20*/SketchUp.app/Contents/MacOS/SketchUp"))
    year = lambda p: int(re.search(r"20\d\d", str(p)).group())
    return str(max(c, key=year)) if c else None


def convert(model, name, folder, step=lambda *a: None, timeout=240):
    exe = find_sketchup()
    if not exe:
        raise RuntimeError("SketchUp was not found on this computer.")
    folder = Path(folder).resolve()
    out, src, stat = folder / "model.skp", folder / "model.p2s", folder / "skp_status.json"
    for f in (out, stat):
        f.unlink(missing_ok=True)
    src.write_bytes(files.p2s(model, name))
    q = lambda p: json.dumps(Path(p).as_posix())
    conv = files.ROOT / "sketchup_extension" / "partition_forge" / "converter.rb"
    rb = folder / "run.rb"
    rb.write_text(f"load {q(conv)}\nUI.start_timer(1.5, false) {{ PartitionForge::Converter.batch({q(src)}, {q(out)}, {q(stat)}) }}\n",
                  encoding="utf-8")
    step("Opening SketchUp", .2)
    proc = subprocess.Popen([exe, "-RubyStartup", str(rb)])
    t0 = time.time()
    while time.time() - t0 < timeout:
        time.sleep(.5)
        step("SketchUp is drawing the model", min(.9, .3 + (time.time() - t0) / timeout))
        if stat.exists():
            try:
                s = json.loads(stat.read_text(encoding="utf-8"))
            except ValueError:
                continue
            if not s.get("ok"):
                raise RuntimeError("SketchUp reported: " + str(s.get("error")))
            if out.exists() and out.stat().st_size > 0:
                return out, s
        if proc.poll() not in (None, 0) and not stat.exists():
            raise RuntimeError("SketchUp closed before saving the file.")
    raise RuntimeError("SketchUp did not finish. If a welcome or sign-in window is open, close it and try again.")
