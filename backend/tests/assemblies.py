"""Drawn pictures of partitions put together from several kinds of parts."""
import cv2
import numpy as np

S = 3                                                         # drawn large, then reduced, for soft edges


def _done(im, seed=1):
    im = cv2.resize(im, None, fx=1 / S, fy=1 / S, interpolation=cv2.INTER_AREA)
    return np.clip(im + np.random.default_rng(seed).normal(0, 1.2, im.shape), 0, 255).astype(np.uint8)


def _canvas(w, h, c=(242, 242, 242)):
    return np.full((h * S, w * S, 3), c, np.uint8)


def _box(im, x0, y0, x1, y1, c):
    cv2.rectangle(im, (int(x0 * S), int(y0 * S)), (int(x1 * S) - 1, int(y1 * S) - 1), c, -1)


def stone():
    """Bronze frame, a grey stone slab above and below, seven upright bars between."""
    im = _canvas(700, 1300)
    _box(im, 100, 60, 600, 1240, (70, 110, 160))
    _box(im, 125, 85, 575, 1215, (242, 242, 242))
    for i in range(7):
        _box(im, 175 + 54 * i, 85, 187 + 54 * i, 1215, (70, 100, 140))
    tex = cv2.GaussianBlur(np.random.default_rng(2).normal(0, 1, (1300 * S // 6, 700 * S // 6)).astype(np.float32), (0, 0), 6)
    tex = cv2.resize(tex / tex.std() * 7, (im.shape[1], im.shape[0]))
    for pts in ([(125, 85), (575, 85), (575, 480), (400, 400), (125, 420)], [(125, 900), (300, 860), (575, 940), (575, 1215), (125, 1215)]):
        m = np.zeros(im.shape[:2], np.uint8)
        cv2.fillPoly(m, [np.array(pts) * S], 1)
        im[m > 0] = np.clip(np.float32([165, 160, 158]) + tex[m > 0][:, None], 0, 255)
    return _done(im)


def _round(im, x0, y0, x1, y1, r, c):
    _box(im, x0 + r, y0, x1 - r, y1, c)
    _box(im, x0, y0 + r, x1, y1 - r, c)
    for x in (x0 + r, x1 - r):
        for y in (y0 + r, y1 - r):
            cv2.circle(im, (int(x * S), int(y * S)), int(r * S), c, -1)


def rings():
    """Two bent frames one inside the other, joined by pins, on a post with a foot."""
    im, k, w = _canvas(600, 1300), (30, 28, 26), (242, 242, 242)
    _round(im, 150, 150, 450, 1100, 90, k)
    _round(im, 164, 164, 436, 1086, 76, w)
    _box(im, 296, 160, 304, 200, k)
    _box(im, 296, 1050, 304, 1090, k)
    _round(im, 194, 194, 406, 1056, 60, k)
    _round(im, 208, 208, 392, 1042, 46, w)
    _box(im, 293, 1098, 307, 1215, k)
    _box(im, 270, 1205, 330, 1218, k)
    return _done(im)


def plates():
    """Three rods under one top bar, each with three plates."""
    im, c = _canvas(700, 1300), (90, 140, 130)
    _box(im, 80, 60, 620, 84, c)
    for i in range(3):
        x = 170 + 180 * i
        _box(im, x - 9, 80, x + 9, 1240, c)
        for a, b in ((180, 470), (500, 800), (830, 1130)):
            _round(im, x - 45, a, x + 45, b, 10, c)
    return _done(im)


def shells():
    """Copper shells on four black rods between two black bars."""
    im, k = _canvas(800, 1300), (28, 26, 25)
    _box(im, 100, 60, 700, 72, k)
    _box(im, 100, 1228, 700, 1240, k)
    for i in range(4):
        x = 160 + 160 * i
        _box(im, x - 8, 66, x + 8, 1234, k)
        for j in range(4):
            y = 170 + 250 * j
            p = [(x - 12, y), (x + 12, y), (x + 12, y + 40), (x + 52, y + 80), (x + 52, y + 160), (x + 12, y + 200), (x + 12, y + 236),
                 (x - 12, y + 236), (x - 12, y + 200), (x - 52, y + 160), (x - 52, y + 80), (x - 12, y + 40)]
            cv2.fillPoly(im, [np.array(p) * S], (60, 88, 140))
    return _done(im)
