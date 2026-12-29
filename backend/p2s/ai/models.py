"""Optional AI models, loaded from local folders only. The app works fully without them.

  models/sam2            facebook/sam2.1-hiera-small          partition isolation in busy photos
  models/depth           depth-anything/Depth-Anything-V2-Small-hf   relative depth hints
  models/dinov2          facebook/dinov2-small                matching repeated parts

`python backend/download_models.py` fetches them once. Nothing is downloaded while the app runs.
"""
import os
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(os.environ.get("P2S_MODELS", Path(__file__).resolve().parents[3] / "models"))
NAMES = ("sam2", "depth", "dinov2")


@lru_cache(1)
def _torch():
    try:
        import torch, transformers                            # noqa: F401
        return torch
    except Exception:
        return None


def available(name):
    d = ROOT / name
    return d.is_dir() and (d / "config.json").exists() and _torch() is not None


def device():
    t = _torch()
    return "cuda" if t is not None and t.cuda.is_available() else "cpu"


def status():
    return dict(device=device(), **{n: available(n) for n in NAMES})


@lru_cache(3)
def _load(name):
    import transformers as T
    p = str(ROOT / name)
    if name == "sam2":
        pr, m = T.Sam2Processor, T.Sam2Model
    elif name == "depth":
        pr, m = T.AutoImageProcessor, T.AutoModelForDepthEstimation
    else:
        pr, m = T.AutoImageProcessor, T.AutoModel
    return (pr.from_pretrained(p, local_files_only=True),
            m.from_pretrained(p, local_files_only=True).to(device()).eval())


def _rgb(bgr):
    from PIL import Image
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def sam2_mask(bgr, box):
    t = _torch()
    pr, m = _load("sam2")
    x = pr(images=_rgb(bgr), input_boxes=[[[float(v) for v in box]]], return_tensors="pt").to(device())
    with t.no_grad():
        o = m(**x)
    ms = pr.post_process_masks(o.pred_masks.cpu(), x["original_sizes"].cpu())[0]
    k = int(o.iou_scores.flatten().argmax())
    a = np.asarray(ms.reshape(-1, *ms.shape[-2:])[k]) > 0
    return a if a.mean() > .02 else None


def depth_map(bgr):
    t = _torch()
    pr, m = _load("depth")
    x = pr(images=_rgb(bgr), return_tensors="pt").to(device())
    with t.no_grad():
        d = m(**x).predicted_depth[0].float().cpu().numpy()
    d = cv2.resize(d, bgr.shape[1::-1], interpolation=cv2.INTER_CUBIC)
    return (d - d.min()) / max(float(np.ptp(d)), 1e-6)


def dino_features(bgr, outlines):
    t = _torch()
    pr, m = _load("dinov2")
    crops = []
    for o in outlines:
        x0, y0 = np.floor(o.min(0)).astype(int).clip(0)
        x1, y1 = np.ceil(o.max(0)).astype(int)
        crops.append(_rgb(bgr[y0:max(y1, y0 + 2), x0:max(x1, x0 + 2)]))
    out = []
    for i in range(0, len(crops), 16):
        x = pr(images=crops[i:i + 16], return_tensors="pt").to(device())
        with t.no_grad():
            out.append(m(**x).last_hidden_state[:, 0].float().cpu().numpy())
    f = np.concatenate(out)
    return f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-9)
