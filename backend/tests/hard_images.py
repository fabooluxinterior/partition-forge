"""Makes difficult versions of known designs: uneven light, blur, low resolution, noise, heavy JPEG."""
import json, os, sys
import numpy as np, cv2
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "samples"))

# openings of a real job the first version got wrong, traced in millimetres (origin top-left), 1200 x 2388
W, H = 1200, 2388
K = W / 251.0
X0, Y0 = 387.0, 178.0
OPEN = [
    [(398, 191), (429, 191), (429, 250), (398, 222)], [(440, 191), (451, 191), (451, 214), (440, 225)],
    [(462, 191), (472, 191), (472, 371), (462, 361)], [(483, 191), (514, 191), (514, 287), (483, 317)],
    [(525, 191), (556, 191), (556, 272), (525, 241)], [(567, 191), (598, 191), (598, 357), (567, 329)],
    [(609, 191), (628, 191), (628, 255), (609, 273)], [(398, 251), (429, 281), (429, 431), (398, 402)],
    [(440, 241), (451, 231), (451, 397), (440, 408)], [(525, 258), (556, 288), (556, 390), (525, 361)],
    [(609, 309), (628, 291), (628, 398), (609, 416)], [(483, 347), (514, 317), (514, 420), (483, 450)],
    [(567, 359), (598, 389), (598, 466), (567, 495)], [(462, 391), (472, 401), (472, 467), (462, 457)],
    [(398, 417), (423, 442), (423, 587), (398, 612)], [(440, 424), (451, 413), (451, 489), (440, 479)],
    [(525, 377), (551, 402), (551, 547), (525, 572)], [(615, 428), (628, 416), (628, 537), (615, 524)],
    [(488, 461), (514, 436), (514, 599), (488, 574)], [(462, 473), (472, 484), (472, 629), (462, 639)],
    [(573, 508), (598, 483), (598, 628), (573, 603)], [(440, 514), (451, 524), (451, 665), (440, 665)],
    [(609, 534), (628, 552), (628, 665), (609, 665)], [(525, 588), (556, 557), (556, 665), (525, 665)],
    [(398, 627), (429, 598), (429, 665), (398, 665)], [(483, 598), (514, 629), (514, 665), (483, 665)],
    [(567, 613), (598, 643), (598, 665), (567, 665)], [(462, 654), (472, 644), (472, 665), (462, 665)]]
OPEN = [[((x - X0) * K, (y - Y0) * K) for x, y in p] for p in OPEN]


def slats(px=0.55, sheen=0.0, wall=(150, 208, 226), metal=(70, 120, 160), m=210):
    s = 3
    k = px * s
    im = np.full((int((H + 2 * m) * k), int((W + 2 * m) * k), 3), wall, np.float32)
    P = lambda p: np.round((np.array(p) + m) * k).astype(np.int32)
    cv2.rectangle(im, tuple(P((0, 0)).tolist()), tuple((P((W, H)) - 1).tolist()), metal, -1)
    mask = np.zeros(im.shape[:2], np.uint8)
    cv2.rectangle(mask, tuple(P((0, 0)).tolist()), tuple((P((W, H)) - 1).tolist()), 1, -1)
    for o in OPEN:
        cv2.fillPoly(im, [P(o)], wall)
        cv2.fillPoly(mask, [P(o)], 0)
    if sheen:                                                 # brushed metal: bright corner to dark corner
        h, w = im.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        t = (xx / w - yy / h * .8 + .5)
        g = 1 + sheen * (1 / (1 + np.exp(-(t - .55) * 9)) - .35)
        im = np.where(mask[..., None] > 0, im * g[..., None], im)
    im = cv2.resize(im, None, fx=1 / s, fy=1 / s, interpolation=cv2.INTER_AREA)
    return np.clip(im + np.random.default_rng(1).normal(0, 1.5, im.shape), 0, 255).astype(np.uint8)


def glare(line=True, strength=1.0, wall=(150, 208, 226), metal=(70, 120, 160)):
    """A patch of the metal reflects the wall colour. Only thin edge lines still separate the two."""
    im = slats(wall=wall, metal=metal).astype(np.float32)
    solid = np.linalg.norm(im - np.float32(metal), axis=2) < 60
    h, w = solid.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = 1 / (1 + np.exp(-((xx / w - yy / h * .9) - .28) * 14)) * strength
    im = np.where(solid[..., None], im * (1 - t[..., None]) + np.float32(wall) * t[..., None], im)
    if line:
        e = solid & (cv2.erode(solid.astype(np.uint8), np.ones((5, 5))) == 0)
        im[e] = im[e] * .72
    return np.clip(cv2.GaussianBlur(im, (0, 0), .7), 0, 255).astype(np.uint8)


def jpeg(im, q): return cv2.imdecode(cv2.imencode(".jpg", im, [1, q])[1], 1)
def small(im, longest):
    f = longest / max(im.shape[:2])
    return cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
def noisy(im, s): return np.clip(im + np.random.default_rng(3).normal(0, s, im.shape), 0, 255).astype(np.uint8)
def lamp(im, a):
    h, w = im.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    g = 1 + a * np.exp(-(((xx / w - .8) / .45) ** 2 + ((yy / h - .15) / .4) ** 2)) - a * .35
    return np.clip(im * g[..., None], 0, 255).astype(np.uint8)


def cases():
    r = lambda n: cv2.imread(str(ROOT / f"samples/{n}_partition.jpg"))
    base = dict(slats=(slats(), 28), slats_sheen=(slats(sheen=.9), 28), slats_dark_sheen=(slats(sheen=1.4, metal=(40, 46, 52)), 28))
    base["slats_bright"] = (slats(sheen=.7, wall=(235, 236, 238), metal=(75, 140, 185)), 28)
    base["slats_grey_wall"] = (slats(sheen=.8, wall=(120, 122, 125), metal=(60, 105, 140)), 28)
    base["slats_glare_line"] = (glare(), 28)
    base["slats_glare_half"] = (glare(line=False, strength=.8), 28)
    base["slats_shadow"] = (glare(line=False, wall=(200, 215, 225), metal=(90, 140, 180), strength=-.55), 28)
    base["slats_glare_jpeg"] = (jpeg(small(glare(), 900), 55), 28)
    for n, holes in dict(metal=8, glass=6, cnc=28).items():
        im = r(n)
        base[f"{n}_small"] = (jpeg(small(im, 420), 80), holes)
        base[f"{n}_blur"] = (cv2.GaussianBlur(im, (0, 0), 3.0), holes)
        base[f"{n}_jpeg"] = (jpeg(im, 18), holes)
        base[f"{n}_noise"] = (noisy(im, 14), holes)
        base[f"{n}_dark"] = (noisy((im * .32).astype(np.uint8), 3), holes)
        base[f"{n}_faded"] = ((im * .45 + 120).astype(np.uint8), holes)
        base[f"{n}_lamp"] = (lamp(im, .45), holes)
        base[f"{n}_phone"] = (jpeg(noisy(lamp(cv2.GaussianBlur(small(im, 900), (0, 0), 1.2), .3), 7), 45), holes)
    base["slats_small"] = (jpeg(small(slats(sheen=.9), 500), 70), 28)
    base["slats_phone"] = (jpeg(noisy(cv2.GaussianBlur(slats(sheen=.9), (0, 0), 2), 8), 40), 28)
    return base
