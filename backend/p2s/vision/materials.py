"""Material category and finish from the ORIGINAL image colours (never from geometry image)."""
import cv2
import numpy as np


def hex_of(lab):
    b = cv2.cvtColor(np.float32([[lab]]), cv2.COLOR_LAB2RGB)[0, 0]
    return "#" + "".join(f"{int(np.clip(v, 0, 1) * 255 + .5):02x}" for v in b)


def metal_name(lab):
    l, a, b = [float(v) for v in lab]
    c, h = np.hypot(a, b), np.degrees(np.arctan2(b, a)) % 360
    if c > 16 and 68 <= h < 105: return "Brass / gold metal"
    if c > 16 and (h < 68 or h > 340): return "Copper / corten metal"
    if c > 16: return "Painted metal"
    if l < 32: return "Black powder-coated metal"
    if l > 84: return "White powder-coated metal"
    return "Grey / aluminium metal"


def material(kind, lab):
    col = hex_of(lab)
    if kind in ("glass", "fluted_glass"):
        return dict(type=kind, name="Fluted glass" if kind == "fluted_glass" else "Clear / tinted glass",
                    color=col, opacity=0.45 if kind == "glass" else 0.6)
    if kind == "wood":
        return dict(type="wood", name="Wood", color=col, opacity=1)
    if kind == "stone":
        return dict(type="stone", name="Stone / marble slab", color=col, opacity=1)
    if kind == "rubber":
        return dict(type="rubber", name="Black gasket", color="#1b1b1d", opacity=1)
    return dict(type="metal", name=metal_name(lab), color=col, opacity=1)


def is_round(L, path_px, w_px):
    """Pipe test: a tube is brightest along its middle, a flat bar is even across its face."""
    p = np.asarray(path_px, float)
    if len(p) < 2 or w_px < 7:
        return False, 0.0
    u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    v = np.linspace(.15, .85, 60) * u[-1]
    c = np.c_[np.interp(v, u, p[:, 0]), np.interp(v, u, p[:, 1])]
    d = np.gradient(c, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    n = np.c_[-d[:, 1], d[:, 0]]
    s = np.linspace(-.36, .36, 15)
    g = c[:, None] + n[:, None] * (s[None, :, None] * w_px)
    x = cv2.remap(L[..., 0], g[..., 0].astype(np.float32), g[..., 1].astype(np.float32), cv2.INTER_LINEAR)
    q = np.median(x, axis=0)
    mid, edge = q[5:10].mean(), (q[:2].mean() + q[-2:].mean()) / 2
    sym = abs(q[:3].mean() - q[-3:].mean())
    k = float(mid - edge)
    return k > 8 and sym < 0.6 * k, k
