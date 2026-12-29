"""Branch A: turn the reference into a standard monochrome geometry image.

The original is never modified; it stays available for material identification.
"""
import cv2
import numpy as np


def _edge_width(g):
    """Typical width in pixels of the strongest edges: about 2 when sharp, more when blurred."""
    g = cv2.medianBlur(g, 3).astype(np.float32)
    s = cv2.GaussianBlur(g, (0, 0), 0.7)
    d = cv2.magnitude(cv2.Sobel(s, cv2.CV_32F, 1, 0, scale=.125), cv2.Sobel(s, cv2.CV_32F, 0, 1, scale=.125))
    t = np.percentile(d, 98.5)
    if t < 1:
        return 2.0
    k = np.ones((17, 17), np.uint8)
    span = cv2.dilate(s, k) - cv2.erode(s, k)
    m = (d >= t) & (d >= cv2.dilate(d, np.ones((3, 3), np.uint8)))
    return float(np.median(span[m] / d[m])) if m.any() else 2.0


def _blockiness(g):
    """How much 8 x 8 JPEG blocks stand out in the flat areas (1 = not at all)."""
    g = g.astype(np.float32)
    d = np.abs(np.diff(g, axis=1))
    flat = d < 12
    c = np.arange(d.shape[1]) % 8
    on, off = d[:, c == 7][flat[:, c == 7]], d[:, c == 3][flat[:, c == 3]]
    if not len(on) or not len(off) or on.mean() - off.mean() < .3:
        return 1.0
    return float((on.mean() + .05) / (off.mean() + .05))


def limit_size(bgr, longest=1700, shortest=1300):
    """Work at the resolution the picture really has. Blurred or heavily compressed pictures hold less
    detail than their pixel count says; shrinking them removes noise and saves time, not information."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    m = max(bgr.shape[:2])
    s = min(1.0, longest / m)
    w, b, n = _edge_width(g), _blockiness(g), noise_level(bgr)
    real = min(1.0, 3.4 / max(w, 1e-3))
    if b > 2.3:
        real = min(real, .62)
    if n > 5:
        real = min(real, .7)
    s = max(min(s, real), min(1.0, shortest / m))
    if m < shortest:
        s = shortest / m
    if abs(s - 1) < .04:
        return bgr, 1.0
    return cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC), s


def noise_level(bgr):
    """Sensor/JPEG noise, 0..255 scale (median of small differences, so edges do not count)."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)[::2, ::2].astype(np.float32)
    k = np.float32([[1, -2, 1], [-2, 4, -2], [1, -2, 1]])
    return float(np.median(np.abs(cv2.filter2D(g, -1, k))) / 0.6745 / 6)


def balance(bgr):
    """Dark, faded or foggy pictures are stretched to full contrast before anything is measured.
    Returns the picture and (lowest, gain), so true material colours can be worked back."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)[::4, ::4]
    lo, hi = np.percentile(g, [0.5, 99.5])
    gain = min(235 / max(hi - lo, 1), 4.0)
    if gain < 1.25:
        return bgr, None
    lut = np.clip((np.arange(256) - lo) * gain + 10, 0, 255).astype(np.uint8)
    return cv2.LUT(bgr, lut), (float(lo), float(gain))


def true_colour(c, tone):
    """LAB colour as it was in the original picture."""
    if not tone:
        return np.asarray(c, float)
    v = cv2.cvtColor(np.float32([[c]]), cv2.COLOR_LAB2BGR)[0, 0].clip(0, 1) * 255
    return cv2.cvtColor(np.float32([[((v - 10) / tone[1] + tone[0]).clip(0, 255) / 255]]), cv2.COLOR_BGR2LAB)[0, 0].astype(float)


def denoise(bgr):
    """Edge-preserving smoothing, as strong as the picture needs. Keeps edge positions."""
    n = noise_level(bgr)
    a = cv2.bilateralFilter(cv2.medianBlur(bgr, 3), 7, max(22, 4 * n), 3)
    return cv2.bilateralFilter(a, 7, max(22, 3 * n), 3) if n > 4 else a


def fill_holes(m):
    """Same result as scipy's binary_fill_holes, many times faster."""
    f = np.pad(m.astype(np.uint8), 1)
    cv2.floodFill(f, None, (0, 0), 2, flags=4)
    return f[1:-1, 1:-1] != 2


def lab(bgr):
    return cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)


def geometry_image(bgr, L=None):
    """Grayscale, even lighting, normalised contrast, reduced highlights."""
    L = (lab(denoise(bgr)) if L is None else L)[..., 0]
    h, w = L.shape
    # remove slow lighting drift with a plane, not a blur: a blur would eat real shapes
    y, x = np.mgrid[0:h:9, 0:w:9]
    A = np.c_[x.ravel() / w, y.ravel() / h, np.ones(x.size)]
    c = np.linalg.lstsq(A, L[::9, ::9].ravel(), rcond=None)[0]
    if abs(c[:2]).max() < 25:
        L = L - (np.arange(w) / w * c[0] + (np.arange(h) / h * c[1])[:, None] + c[2]).astype(np.float32) + float(L[::5, ::5].mean())
    lo, hi = np.percentile(L[::4, ::4], [0.5, 99.5])
    g = np.clip((L - lo) / max(hi - lo, 1e-3), 0, 1)
    g = np.where(g > 0.96, 0.96 + (g - 0.96) * 0.3, g)        # compress specular highlights
    return (g * 255).astype(np.uint8)


def edge_image(gray):
    v = float(np.median(gray[::4, ::4]))
    return cv2.Canny(gray, max(15, 0.35 * v), max(45, 0.8 * v), L2gradient=True)
