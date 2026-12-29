"""Steps 1-3 of the pipeline: photo in, classified regions with outlines out."""
import cv2
import numpy as np
from ..imaging import normalize as N, isolate as I
from ..imaging.normalize import fill_holes
from ..ai import models as ai
from . import segment as S
from .curves import straight_sides


def _ellipse_fix(nodes):
    """In a flattened perspective view real circles must be round; use them to correct the aspect."""
    r = []
    for d in nodes:
        o = d["outline"].astype(np.float32)
        if len(o) < 60 or np.ptp(o, axis=0).min() < 30:
            continue
        (cx, cy), _, _ = cv2.fitEllipse(o)
        w, h = np.ptp(o, axis=0) / 2
        k = np.hypot((o[:, 0] - cx) / w, (o[:, 1] - cy) / h)
        if np.abs(k - 1).max() < max(0.02, 1.2 / min(w, h)) and 0.9 < w / h < 1.1:
            r.append(w / h)
    return float(np.median(r)) if r and np.ptp(r) < 0.03 else None


def run(bgr, step=lambda *a: None, quad=None, straighten="auto", full_image=False, aspect=None,
        classes=None, manual=None, use_ai=True):
    """Returns (result dict for JSON, arrays dict for images and later stages)."""
    cv2.setRNGSeed(7)                                         # same photo in, same model out, every time
    warn = []
    step("Normalising image", .08)
    im, scale = N.limit_size(bgr)
    im, tone = N.balance(im)
    if min(bgr.shape[:2]) < 500:
        warn.append("Small image: thin profiles and fine cutouts will be less accurate. Use 1500 px or more if you can.")

    step("Removing background", .2)
    mask = None
    L = N.lab(N.denoise(im))
    shift = np.zeros(2)
    page = I.backdrop(L) if quad is None and not full_image else None
    if page:                                                  # work inside the backdrop, leave the page margins out
        x0, y0, x1, y1 = page
        # the partition runs to the edge of the backdrop: add a strip of wall above and below it
        pad = max(24, int(.04 * (y1 - y0)))
        im, L = im[y0:y1, x0:x1], L[y0:y1, x0:x1]
        e = max(4, im.shape[1] // 25)
        c, l = ([float(v) for v in np.median(a[:, :e].reshape(-1, 3), 0)] for a in (im, L))
        im = cv2.copyMakeBorder(im, pad, pad, 0, 0, cv2.BORDER_CONSTANT, value=c)
        L = cv2.copyMakeBorder(L, pad, pad, 0, 0, cv2.BORDER_CONSTANT, value=l)
        shift = np.array([x0, y0 - pad], float)
    first = I.silhouette(im, full_image=full_image, L=L)
    if use_ai and first["confidence"] < .9 and not full_image and ai.available("sam2"):
        step("Isolating the partition with SAM 2", .28)
        h, w = im.shape[:2]
        box = [0.04 * w, 0.04 * h, .96 * w, .96 * h]
        if quad is not None:
            q = np.asarray(quad) * scale
            box = [*q.min(0), *q.max(0)]
        try:
            mask = ai.sam2_mask(im, box)
            if mask is not None:
                first = I.silhouette(im, ai_mask=mask, L=L)
        except Exception as e:
            warn.append(f"SAM 2 could not run ({type(e).__name__}); used the built-in method.")
    auto = I.auto_quad(first["mask"]) if not full_image else None
    if auto is not None and I.is_skewed(auto) and min(I.sides_on_edges(auto, L)) < .75:
        auto = None                                           # a shadow, not a tilted view
    q = np.asarray(quad, float) * scale if quad is not None else auto

    step("Straightening the view", .35)
    work, sil, skew = im, first, False
    if q is not None and straighten != "off" and (quad is not None or I.is_skewed(q)):
        skew = True
        asp = aspect or I.quad_aspect(I.order_quad(q), im.shape[:2])
        work, _ = I.rectify(im, q, aspect=asp)
        L = N.lab(N.denoise(work))
        sil = I.silhouette(work, L=L)
        if sil["confidence"] < .9 or quad is not None and first["confidence"] < .9:
            m = max(work.shape[:2]) * .05 / 1.1
            k = np.zeros(work.shape[:2], bool)
            k[int(m):int(work.shape[0] - m), int(m):int(work.shape[1] - m)] = True
            sil = dict(mask=k, bg=sil["bg"], method="your corner points" if quad is not None else first["method"],
                       confidence=.7 if quad is not None else first["confidence"])
    if sil["confidence"] < .5:
        warn.append("The background is busy, so the outline is a rough guess. Set the four corner points, "
                    "then use Detect again.")

    step("Separating components", .5)
    nodes = S.segment(L, sil["mask"], sil["bg"], strict=sil["method"] == "frame colour")
    if skew and aspect is None:
        k = _ellipse_fix(nodes)
        if k and abs(k - 1) > .002:
            step("Correcting proportions from round shapes", .6)
            # a new width is only a stretch: scale what was measured instead of measuring again
            w2 = int(round(work.shape[1] / k))
            f = w2 / work.shape[1]
            work, L = cv2.resize(work, (w2, work.shape[0])), cv2.resize(L, (w2, L.shape[0]))
            sil["mask"] = cv2.resize(sil["mask"].astype(np.uint8), (w2, L.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
            for d in nodes:
                d["outline"] = d["outline"] * [f, 1]
        elif k is None:
            warn.append("The photo was taken at an angle. Width and height cannot both be read from it exactly: "
                        "enter both if you know them.")
    if not nodes:
        raise ValueError("No partition was found. Set the four corner points around it, or tick "
                         "'Partition fills the image'.")

    step("Tracing edges", .75)
    gray = N.geometry_image(work, L)
    edges = N.edge_image(gray)
    depth = None
    if use_ai and ai.available("depth"):
        step("Estimating relative depth", .82)
        try:
            depth = ai.depth_map(work)
        except Exception as e:
            warn.append(f"Depth Anything could not run ({type(e).__name__}).")
    if use_ai and ai.available("dinov2"):
        step("Matching repeated parts", .88)
        try:
            _harmonise(nodes, work)
        except Exception as e:
            warn.append(f"DINOv2 could not run ({type(e).__name__}).")

    for i, m in enumerate(manual or []):                      # regions the user drew
        o = np.asarray(m["points"], float)
        host = [d for d in nodes if d["kind"] == "structure" and
                cv2.pointPolygonTest(d["outline"].astype(np.float32), tuple(map(float, o.mean(0))), False) > 0]
        nodes.append(dict(id=f"m{i + 1}", kind="cell", cls=m["cls"], confidence=1.0, reason="drawn by you",
                          lab=_mean_lab(L, o), outline=np.r_[o, o[:1]],
                          parent=min(host, key=lambda d: d["area"])["id"] if host else None,
                          area=float(cv2.contourArea(o.astype(np.float32))), manual=True))
    for d in nodes:
        if classes and d["id"] in classes:
            d.update(cls=classes[d["id"]], confidence=1.0, reason="set by you")
        if depth is not None:
            m = np.zeros(depth.shape, np.uint8)
            cv2.fillPoly(m, [np.round(d["outline"]).astype(np.int32)], 1)
            d["depth_hint"] = float(np.median(depth[m > 0])) if m.any() else None

    # overall size from the straight sides where there are any, so a nick or a halo does not count
    top = []
    for d in nodes:
        if d["parent"] is None:
            v = straight_sides(d["outline"], 1.0) if len(d["outline"]) > 40 else None
            top.append(d["outline"] if v is None else v)
    top = np.concatenate(top)
    b0, b1 = top.min(0), top.max(0)
    kinds = {d["cls"] for d in nodes}
    if "glass" in kinds and any(d["cls"] == "glass" and d["confidence"] < .5 for d in nodes):
        warn.append("Glass and empty openings look alike against this background. Check the coloured regions "
                    "and correct any that are wrong.")
    res = dict(tone=tone, size=[work.shape[1], work.shape[0]], bounds=[*b0.tolist(), *b1.tolist()],
               method=sil["method"], confidence=sil["confidence"], straightened=skew, warnings=warn,
               quad=((I.order_quad(q) + shift) / scale).tolist() if q is not None else None,
               original_size=[bgr.shape[1], bgr.shape[0]], ai=ai.status(),
               regions=[dict(id=d["id"], kind=d["kind"], cls=d["cls"], confidence=d["confidence"], reason=d["reason"],
                             parent=d["parent"], depth_hint=d.get("depth_hint"), lab=[float(v) for v in d["lab"]],
                             **(dict(parts=[dict(outline=np.round(p["outline"], 3).tolist(), lab=[float(v) for v in p["lab"]], rod=bool(p["rod"])) for p in d["parts"]]) if d.get("parts") else {}),
                             outline=np.round(d["outline"], 3).tolist(), manual=d.get("manual", False)) for d in nodes])
    return res, dict(L=L, work=work, gray=gray, edges=edges, mask=fill_holes(sil["mask"]))


def _mean_lab(L, o):
    m = np.zeros(L.shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round(o).astype(np.int32)], 1)
    return np.median(L[m > 0], axis=0) if m.any() else np.array([50, 0, 0])


def _harmonise(nodes, work):
    """Repeated cells that look the same to DINOv2 get the same class."""
    cells = [d for d in nodes if d["kind"] == "cell"]
    if not 3 <= len(cells) <= 200:
        return
    F = ai.dino_features(work, [d["outline"] for d in cells])
    sim = F @ F.T
    for i, d in enumerate(cells):
        if d["confidence"] < .75:
            like = [c for j, c in enumerate(cells) if j != i and sim[i, j] > .93 and c["confidence"] > .8]
            if len(like) >= 2:
                k = max({c["cls"] for c in like}, key=lambda t: sum(c["cls"] == t for c in like))
                if d["cls"] != k:
                    d.update(cls=k, reason="matches similar parts nearby")
