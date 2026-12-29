"""Partitions put together from different parts: slabs of stone in a frame, a lattice between them."""
import cv2
import numpy as np
from scipy import ndimage as ndi
from ..imaging.normalize import fill_holes


def _open(m, r):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    p = np.pad(m.astype(np.uint8), r + 1)
    return cv2.morphologyEx(p, cv2.MORPH_OPEN, k)[r + 1:-r - 1, r + 1:-r - 1] > 0


def frame_lines(l, region, body):
    """Inner edge of a rectangular outer frame, found as a straight line along each side.
    Returns the inner rectangle (y0, y1, x0, x1) or None."""
    ys, xs = np.nonzero(body.any(1))[0], np.nonzero(body.any(0))[0]
    y0, y1, x0, x1 = ys[0], ys[-1] + 1, xs[0], xs[-1] + 1
    if body[y0:y1, x0:x1].mean() < .965 or min(y1 - y0, x1 - x0) < 90:
        return None
    g = cv2.GaussianBlur(l, (0, 0), 1.0)
    side = min(y1 - y0, x1 - x0)
    far = max(10, int(.13 * side))
    got = []
    for k in range(4):                                        # each side in turn becomes the top one
        s = np.rot90(g[y0:y1, x0:x1], k)[:far + 4]
        d = np.linalg.norm(s[2:] - s[:-2], axis=2)[:, int(.06 * s.shape[1]):int(.94 * s.shape[1])]
        lim = float(np.clip(2.5 * np.median(d), 3, 5))
        # a long straight edge shows in most columns at one depth, a texture in few
        share = (cv2.dilate(d, np.ones((3, 1), np.uint8)) > lim).mean(1)
        share[:4] = 0
        i = [j for j in range(4, len(share)) if share[j] > .5 and share[j] >= share[max(0, j - 3):j + 4].max()]
        got.append(max(j for j in i if share[j] > .8 * share[i].max()) + 1 if i else None)
    for a in range(4):                                        # frames are the same on opposite sides
        got[a] = got[a] or got[(a + 2) % 4]
    if None in got:
        return None
    top, right, bottom, left = got
    if max(got) > 3.2 * min(got):
        return None
    return y0 + top, y1 - bottom, x0 + left, x1 - right


def slabs(l, region, dist, noise, wall):
    """A framed panel with large solid pieces in it (stone, board) and something open between them.
    Returns dict(inner rectangle mask, slabs, rest, open) or None."""
    h, w = region.shape
    body = _open(region, max(4, int(.05 * min(np.ptp(np.nonzero(region)[1]), np.ptp(np.nonzero(region)[0])))))
    if body.sum() < .5 * region.sum():
        return None
    box = frame_lines(l, region, body)
    if box is None:
        return None
    y0, y1, x0, x1 = box
    W = min(y1 - y0, x1 - x0)
    see = dist[y0:y1, x0:x1] < max(4.0, 1.6 * noise)          # the wall shows through here
    q = l[y0:y1, x0:x1]
    see |= (q[..., 0] > 95) & (np.hypot(q[..., 1] - wall[1], q[..., 2] - wall[2]) < 6) & (wall[0] < 90)      # lamp light on the wall behind
    if wall[0] > 86:                                          # a white wall: evenly lit openings can be a touch brighter
        see |= (q[..., 0] > min(wall[0] + .8, 98.5)) & (np.hypot(q[..., 1] - wall[1], q[..., 2] - wall[2]) < 5)
    see = cv2.morphologyEx(see.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lb, st, _ = cv2.connectedComponentsWithStats(see, connectivity=4)
    ok = st[:, 4] > max(40, .0004 * see.size)
    ok[0] = False
    see = ok[lb]
    if not .08 < see.mean() < .8:
        return None
    r = max(6, int(.13 * W))
    # (the outermost few pixels are the frame's own edge: judge by what lies just inside them)
    pad = np.pad(~see[4:-4, 4:-4], r + 5, mode="reflect")
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    big = cv2.morphologyEx(pad.astype(np.uint8), cv2.MORPH_OPEN, k)[r + 1:-r - 1, r + 1:-r - 1]
    n, lb, st, _ = cv2.connectedComponentsWithStats(big, connectivity=4)
    sides = [lb[5], lb[-6], lb[:, 5], lb[:, -6]]              # a slab fills the frame along at least one side
    ids = [i for i in range(1, n) if st[i, 4] > .04 * see.size and max((s == i).mean() for s in sides) > .85]
    if not ids:
        return None
    # openings right up to their edges, now that the metal between them can be seen
    D = dist[y0:y1, x0:x1]
    near = cv2.dilate(see.astype(np.uint8), np.ones((2 * r + 1,) * 2, np.uint8)) > 0
    mid = near & ~see & ~np.isin(lb, ids)
    metal = float(np.percentile(D[mid], 70)) if mid.any() else 0
    wide = D < max(4.0, 1.6 * noise, .42 * metal)
    n2, l2 = cv2.connectedComponents((wide & ~np.isin(lb, ids)).astype(np.uint8), connectivity=4)
    keep = np.zeros(n2, bool)
    keep[np.unique(l2[see])] = True
    keep[0] = False
    see = keep[l2]
    bar = cv2.distanceTransform((~see & ~(lb > 0)).astype(np.uint8), cv2.DIST_L2, 3)[near & ~see]
    bar = max(2, int(np.percentile(bar, 60))) if len(bar) else 2      # about half a lattice bar
    # the exact border of each slab: the strongest edge between its middle and the open part
    mark = np.zeros(see.shape, np.int32)
    core = cv2.erode(np.isin(lb, ids).astype(np.uint8), np.ones((2 * (r // 3) + 1,) * 2, np.uint8), borderValue=1) > 0
    mark[core] = lb[core]
    mark[(cv2.dilate(see.astype(np.uint8), np.ones((2 * bar + 1,) * 2, np.uint8)) > 0) & ~core] = n + 1
    sm = cv2.bilateralFilter(l[y0:y1, x0:x1].astype(np.float32), 7, 12, 3)
    lo, hi = np.percentile(sm.reshape(-1, 3), [1, 99], axis=0)
    im = np.clip((sm - lo.min()) / max(float((hi - lo).max()), 20) * 255, 0, 255)
    cv2.watershed(np.ascontiguousarray(np.clip(im, 0, 255).astype(np.uint8)), mark)
    parts = []
    ring = region.copy()
    ring[y0:y1, x0:x1] = False
    steel = np.median(l[ring][::7], 0)
    soft = cv2.blur(l[y0:y1, x0:x1], (9, 9))
    for i in ids:
        lim = cv2.dilate((lb == i).astype(np.uint8), np.ones((2 * (r // 2) + 1,) * 2, np.uint8)) > 0
        m = _open(np.pad((mark == i) & lim, 9, mode="edge"), 5)[9:-9, 9:-9]
        if m.any():                                           # parts of the lattice in the metal's own colour are not slab
            c = np.median(soft[m][::5], 0)
            if np.linalg.norm(c - steel) > 9:
                like = np.linalg.norm(soft - steel, axis=2) < .8 * np.linalg.norm(soft - c, axis=2)
                m = _open(np.pad(m & ~_open(like, 5), 9, mode="edge"), 5)[9:-9, 9:-9]
        n2, l2, s2, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=4)
        if n2 < 2:
            return None
        parts.append(fill_holes(l2 == 1 + int(s2[1:, 4].argmax())))
    # the dark line along a slab is its own edge in shade, not a bar
    metal = ~see & ~np.any(parts, axis=0)
    odd = metal & (np.linalg.norm(l[y0:y1, x0:x1] - steel, axis=2) > 24)
    for j, m in enumerate(parts):
        # thin leftovers along a slab that look like the slab belong to it
        c = np.median(soft[m][::5], 0)
        q = l[y0:y1, x0:x1]
        alike = metal & (np.linalg.norm(q - c, axis=2) < .8 * np.linalg.norm(q - steel, axis=2))
        alike &= cv2.dilate(m.astype(np.uint8), np.ones((2 * (r // 3) + 1,) * 2, np.uint8)) > 0
        g = _open(np.pad(m | alike, 9, mode="edge"), 2)[9:-9, 9:-9] & ~see
        n2, l2, s2, _ = cv2.connectedComponentsWithStats(g.astype(np.uint8), connectivity=4)
        m = l2 == 1 + int(s2[1:, 4].argmax())
        strip = odd & (cv2.dilate(m.astype(np.uint8), np.ones((4 * bar + 5,) * 2, np.uint8)) > 0)
        g = cv2.morphologyEx(np.pad(m | strip, 9, mode="edge").astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        g = _open(g > 0, max(3, bar + 1))[9:-9, 9:-9]
        parts[j] = (m | g) & ~see
    out = dict(box=box, slabs=[], see=np.zeros(region.shape, bool))
    for m in parts:
        q = np.zeros(region.shape, bool)
        q[y0:y1, x0:x1] = m
        out["slabs"].append(q)
    out["see"][y0:y1, x0:x1] = see & ~np.any(parts, axis=0)
    return out


def two_metals(l, region, frame, dist):
    """Coloured pieces carried by black or grey rods (copper shells on black steel). Returns (pieces, rods) as masks, or None."""
    core = (cv2.erode(frame.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (dist > 9)
    if core.sum() < 4000:
        return None
    g = cv2.GaussianBlur(l, (0, 0), 1.0)
    c = np.hypot(g[..., 1], g[..., 2])
    mid = float(np.median(c[core]))
    if mid < 11:                                              # no strong colour: shading would decide, not material
        return None
    plain = c < .5 * mid
    share = (plain & core).sum() / core.sum()
    if not .04 < share < .6 or np.median(g[..., 0][plain & core]) > np.median(g[..., 0][core]) - 6:
        return None
    body = region & ~plain & (frame | (c > .7 * mid) & (dist > 8))
    m = _open(body, 3)
    # pieces that follow each other on a rod are parted by a thin dark joint right across
    L = l[..., 0].astype(np.float32)
    dip = cv2.morphologyEx(L, cv2.MORPH_CLOSE, np.ones((9, 1), np.uint8)) - L > 5
    k, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=4)
    for i in range(1, k):
        x, y, w, h, a = st[i]
        q = np.s_[y:y + h, x:x + w]
        one = lab[q] == i
        n = one.sum(1)
        s = (dip[q] & one).sum(1) / np.maximum(n, 1)
        s = np.convolve(s, [.5, 1, .5], "same")
        for j in range(4, h - 4):
            if s[j] > .75 and s[j] >= s[max(0, j - 12):j + 13].max() and n[j] < .6 * n.max():
                m[q][max(0, j - 1):j + 2][one[max(0, j - 1):j + 2]] = False
    k, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=4)
    size = st[1:, 3][st[1:, 4] > 300]
    if len(size) >= 8:                                        # pieces twice or three times the usual length are several in a row
        unit = float(np.median(size[size < 1.5 * np.percentile(size, 20)]))
        for i in range(1, k):
            x, y, w, h, a = st[i]
            parts = int(round(h / unit))
            if not 2 <= parts <= 6 or abs(h - parts * unit) > .12 * unit * parts:
                continue
            q = np.s_[y:y + h, x:x + w]
            one = lab[q] == i
            n = one.sum(1).astype(float)
            s = (dip[q] & one).sum(1) / np.maximum(n, 1)
            for j in range(1, parts):
                c, e = int(j * h / parts), max(6, int(.07 * unit))
                at = c - e + int(np.argmax(s[c - e:c + e] - .8 * n[c - e:c + e] / n.max() - .002 * abs(np.arange(-e, e))))
                m[q][at - 1:at + 1][one[at - 1:at + 1]] = False
        k, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=4)
    big = [i for i in range(1, k) if st[i, 4] > max(300, .1 * np.sort(st[1:, 4])[-min(8, k - 1):].mean())]
    if len(big) < 4 or sum(st[i, 4] for i in big) < .3 * frame.sum():
        return None
    got = [fill_holes(lab == i) for i in big]
    dark = region & (dist > 9) & (l[..., 0] < np.median(g[..., 0][core]) + 6) & ~cv2.dilate(np.any(got, axis=0).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    k, lab, st, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8), connectivity=4)
    return got, [lab == i for i in range(1, k) if st[i, 4] > 60 and cv2.distanceTransform(np.pad(lab == i, 1).astype(np.uint8), cv2.DIST_L2, 3).max() > .95]
