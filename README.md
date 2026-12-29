# Partition Forge

Turns a picture of a metal, glass or CNC partition into separate, editable 3D solids. 

**Live version:** https://fabooluxinterior.github.io/partition-forge/

There are two versions with the same geometry engine:

- **Web:** runs inside the browser, on the visitor's own computer. No server and no uploads. Projects are saved in that browser only. The first visit downloads about 70 MB.
- **Desktop:** runs on your PC. Faster, saves .skp automatically when SketchUp is installed, and can use the optional AI models.

## Start the desktop version (Windows)

1. Install Python 3.12, 64-bit, from python.org.
2. Unzip the folder and double-click `start_windows.bat`. The first start installs everything and needs internet once.
3. The app opens at http://127.0.0.1:8765. Keep the black window open while you work.

Linux or macOS: `./start.sh`

## Use

1. Upload a picture. Front-on, evenly lit and 1500 px or larger gives the best result.
2. Check the coloured regions. Click one to correct it. Use **Set corners** if the partition was not found, or **Draw a missing region**.
3. Enter one real measurement, then **Generate 3D**.
4. Click any part to edit it. Joints follow: widen an upright and the rails shorten.
5. Fields marked *estimate* cannot be read from a picture. Set the real values before you fabricate.
6. Export.

## SketchUp (.skp)

Only SketchUp can write a real .skp file, so desktop SketchUp must be installed.

- **Automatic:** when SketchUp is on this computer, **Export SKP** opens it, draws native groups, saves the .skp and closes it. If SketchUp is in an unusual place, set the `SKETCHUP_EXE` environment variable to its full path.
- **By hand:** install `partition_forge.rbz` once in Extension Manager, then use Extensions > Import Partition Forge Model on a `.p2s` file.

## Optional AI models (NVIDIA GPU)

Run `install_ai_windows.bat`. The app works without them.

| Model | Used for |
|---|---|
| SAM 2.1 small | Finding the partition when the background is busy |
| Depth Anything V2 small | A relative depth value stored with each part (`depth_hint`). It never sets a dimension |
| DINOv2 small | Giving repeated, look-alike areas the same type |

## What it recognises

- Pierced and laser-cut screens, up to about 1,700 cutouts, also where light or shade changes across the panel
- Frames with straight, angled and curved profiles, glass and fluted glass panes
- Stone or board slabs in a frame, with a lattice or bars between them
- Bent rings, one inside another, on posts; cane infill
- Plates or coloured shells carried on rods

## How it works

| Folder | Job |
|---|---|
| `backend/p2s/imaging` | Monochrome geometry image, background removal, perspective correction |
| `backend/p2s/vision` | Regions, sub-pixel outlines, lines/arcs/splines, frame members, materials |
| `backend/p2s/ai` | Optional AI models |
| `backend/p2s/reconstruct.py` | Regions + real size -> named parts |
| `backend/p2s/cad` | OpenCascade solids and model checks |
| `backend/p2s/export` | GLB, OBJ, STL, STEP, DXF, SketchUp |
| `web` | Browser engine and its build script |
| `sketchup_extension` | The SketchUp importer (Ruby) |
| `frontend` | React, TypeScript, Three.js interface |
| `samples` | Example pictures with known true sizes |
| `data/projects` | Your projects |

Jobs run in a built-in background queue, one at a time. Redis and Celery are not needed for one computer.

## Develop

    .venv/Scripts/python -m pip install -r requirements-dev.txt
    .venv/Scripts/python -m pytest backend/tests
    cd frontend && npm install && npm run dev      (with backend/run.py also running)
    npm run build                                  (updates the interface that the app serves)

## Publish the web version

    python web/build_engine.py <unpacked pyodide-314.0.8 folder>
    cd frontend && npm install && npm run build:web

Copy `frontend/dist-web` to the `gh-pages` branch. `web/kernel.js` and `web/python/build123d.py` connect the shared Python code to the browser build of OpenCascade.

## Limits

- One picture shows one face. Depth, wall thickness, glass thickness and the back are estimates.
- Very busy photos, strong reflections and people or furniture in front of the partition need corner points or manual corrections.
- Relief carving is not rebuilt; CNC panels are flat sheets with cutouts.
- Shaped shells and plates are made flat; their bend cannot be measured from a front view.
