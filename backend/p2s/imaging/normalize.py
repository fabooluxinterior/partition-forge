"""Branch A: turn the reference into a standard monochrome geometry image.

The original is never modified; it stays available for material identification.
"""
import cv2
import numpy as np


def limit_size(bgr, longest=2000, shortest=900):
    """Work at a resolution where thin profiles are several pixels wide."""
    h, w = bgr.shape[:2]
    m = max(h, w)
    s = longest / m if m > longest else (shortest / m if m < shortest else 1.0)
    if s == 1.0:
        return bgr, 1.0
    return cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC), s


def denoise(bgr):
    """Edge-preserving smoothing: removes sensor/JPEG noise, keeps edge position."""
    return cv2.bilateralFilter(cv2.medianBlur(bgr, 3), 7, 22, 3)


def lab(bgr):
    return cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)


def geometry_image(bgr):
    """Grayscale, even lighting, normalised contrast, reduced highlights."""
    L = lab(denoise(bgr))[..., 0]
    h, w = L.shape
    # remove slow lighting drift with a plane, not a blur: a blur would eat real shapes
    yy, xx = np.mgrid[0:h, 0:w]
    A = np.c_[xx.ravel() / w, yy.ravel() / h, np.ones(h * w)]
    idx = np.random.default_rng(0).choice(h * w, min(20000, h * w), replace=False)
    c = np.linalg.lstsq(A[idx], L.ravel()[idx], rcond=None)[0]
    if abs(c[:2]).max() < 25:
        L = L - (A @ c).reshape(h, w) + L.mean()
    lo, hi = np.percentile(L, [0.5, 99.5])
    g = np.clip((L - lo) / max(hi - lo, 1e-3), 0, 1)
    g = np.where(g > 0.96, 0.96 + (g - 0.96) * 0.3, g)        # compress specular highlights
    return (g * 255).astype(np.uint8)


def edge_image(gray):
    v = float(np.median(gray))
    return cv2.Canny(gray, max(15, 0.35 * v), max(45, 0.8 * v), L2gradient=True)
