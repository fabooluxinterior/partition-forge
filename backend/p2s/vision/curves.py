"""Contours -> lines, arcs, circles and splines (never a coarse polygon).

A path is a list of primitives in millimetres:
  {"t":"L","p":[a,b]}  {"t":"A","p":[start,mid,end]}  {"t":"S","p":[...]}  {"t":"C","c":[x,y],"r":r}
"""
import math
import numpy as np


# ---------------------------------------------------------------- evaluate ---

def circle3(a, b, c):
    a, b, c = map(np.asarray, (a, b, c))
    d = 2 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]))
    if abs(d) < 1e-9:
        return None
    s = [p @ p for p in (a, b, c)]
    x = (s[0] * (b[1] - c[1]) + s[1] * (c[1] - a[1]) + s[2] * (a[1] - b[1])) / d
    y = (s[0] * (c[0] - b[0]) + s[1] * (a[0] - c[0]) + s[2] * (b[0] - a[0])) / d
    o = np.array([x, y])
    return o, float(np.linalg.norm(a - o))


def straighten(path):
    """An "arc" through three points in line has no centre: it is a line."""
    out = []
    for s in path:
        if s["t"] == "A":
            c = circle3(*s["p"])
            if c is None or c[1] > 400 * np.linalg.norm(np.subtract(s["p"][-1], s["p"][0])) + 1e-9:
                s = {"t": "L", "p": [s["p"][0], s["p"][-1]]}
        out.append(s)
    return out


def arc_angles(p):
    o, r = circle3(*p)
    a = [math.atan2(*(np.asarray(q) - o)[::-1]) for q in p]
    sw = (a[2] - a[0]) % (2 * math.pi)
    if (a[1] - a[0]) % (2 * math.pi) > sw:
        sw -= 2 * math.pi
    return o, r, a[0], sw


def sample(pr, tol=0.25):
    """Points along one primitive with at most `tol` mm chord error."""
    if pr["t"] == "L":
        return np.array(pr["p"], float)
    if pr["t"] == "S":
        p = np.array(pr["p"], float)
        if len(p) < 3:
            return p
        u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        from scipy.interpolate import CubicSpline
        cs = CubicSpline(u, p)
        k = max(4, int(math.ceil(u[-1] / (len(p) - 1) / max(2.0, 8 * tol))))
        v = np.unique(np.concatenate([np.linspace(u[i], u[i + 1], min(k, 8) + 1) for i in range(len(u) - 1)]))
        return cs(v)
    if pr["t"] == "A" and circle3(*pr["p"]) is None:
        return np.array([pr["p"][0], pr["p"][-1]], float)
    if pr["t"] == "C":
        n = max(24, int(math.ceil(math.pi / math.acos(max(-1, 1 - tol / max(pr["r"], tol * 1.01))))))
        a = np.linspace(0, 2 * math.pi, n + 1)
        return np.c_[pr["c"][0] + pr["r"] * np.cos(a), pr["c"][1] + pr["r"] * np.sin(a)]
    o, r, a0, sw = arc_angles(pr["p"])
    n = max(4, int(math.ceil(abs(sw) / (2 * math.acos(max(-1, 1 - tol / max(r, tol * 1.01)))))))
    a = a0 + np.linspace(0, sw, n + 1)
    return np.c_[o[0] + r * np.cos(a), o[1] + r * np.sin(a)]


def points(path, tol=0.25):
    out = [sample(path[0], tol)]
    for p in path[1:]:
        out.append(sample(p, tol)[1:])
    return np.concatenate(out)


def transform(path, f):
    path = straighten(path)
    g = lambda q: [float(v) for v in f(np.asarray(q, float))]
    out = []
    for p in path:
        if p["t"] == "C":
            c = f(np.asarray(p["c"], float))
            e = f(np.asarray(p["c"], float) + [p["r"], 0])
            out.append({"t": "C", "c": [float(v) for v in c], "r": float(np.linalg.norm(e - c))})
        else:
            out.append({"t": p["t"], "p": [g(q) for q in p["p"]]})
    return out


# --------------------------------------------------------------------- fit ---

def fit_circle(p):
    A = np.c_[2 * p, np.ones(len(p))]
    x = np.linalg.lstsq(A, (p ** 2).sum(1), rcond=None)[0]
    c = x[:2]
    return c, math.sqrt(max(x[2] + c @ c, 1e-9))


def _line_err(p):
    d = p[-1] - p[0]
    n = np.linalg.norm(d)
    if n < 1e-9:
        return 1e9
    c = p.mean(0)
    u = np.linalg.svd(p - c, full_matrices=False)[2][0]
    return float(np.abs((p - c) @ [-u[1], u[0]]).max())


def _arc_err(p):
    c, r = fit_circle(p)
    return float(np.abs(np.linalg.norm(p - c, axis=1) - r).max()), c, r


def _mk_line(p):
    c = p.mean(0)
    u = np.linalg.svd(p - c, full_matrices=False)[2][0]
    if u @ (p[-1] - p[0]) < 0:
        u = -u
    return {"t": "L", "p": [c + u * ((p[0] - c) @ u), c + u * ((p[-1] - c) @ u)]}


def _mk_arc(p):
    _, c, r = _arc_err(p)
    if circle3(p[0], p[len(p) // 2], p[-1]) is None:
        return _mk_line(p)
    on = lambda q: c + (q - c) / np.linalg.norm(q - c) * r
    return {"t": "A", "p": [on(p[0]), on(p[len(p) // 2]), on(p[-1])]}


def _mk_spline(p, tol):
    u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if len(p) >= 6:
        try:
            from scipy.interpolate import splev, splprep
            w = np.ones(len(p))
            w[[0, -1]] = 20
            tck, uu = splprep(p.T, u=u, w=w, s=len(p) * (0.35 * tol) ** 2)
            f = lambda v: np.array(splev(v, tck)).T
        except Exception:
            f = lambda v: np.c_[np.interp(v, u, p[:, 0]), np.interp(v, u, p[:, 1])]
    else:
        f = lambda v: np.c_[np.interp(v, u, p[:, 0]), np.interp(v, u, p[:, 1])]
    ref = f(u)
    for n in (5, 7, 9, 13, 17, 25, 37, 55, 81):               # fewest knots that hold the shape
        q = f(np.linspace(0, u[-1], min(n, max(4, len(p)))))
        c = sample({"t": "S", "p": q}, tol / 4)
        d = np.abs(np.interp(u, np.linspace(0, u[-1], len(c)), np.arange(len(c))))
        near = np.min(np.linalg.norm(ref[::max(1, len(ref) // 80), None] - c[None], axis=2), axis=1)
        if near.max() < 0.6 * tol:
            break
    return {"t": "S", "p": [x for x in q]}


def fit_open(p, tol, depth=0):
    """Best small set of primitives for a smooth open run of points."""
    if len(p) < 4 or _line_err(p) < tol:
        return [_mk_line(p)]
    if len(p) >= 6 and _arc_err(p)[0] < tol and _arc_err(p)[2] < 200 * np.linalg.norm(p[-1] - p[0]):
        return [_mk_arc(p)]
    if depth < 5:
        best = None
        for kind, err, need in (("L", _line_err, 0.22), ("A", lambda q: _arc_err(q)[0], 0.22)):
            lo, hi = 4, len(p)
            while hi - lo > 1:
                m = (lo + hi) // 2
                if err(p[:m]) < tol:
                    lo = m
                else:
                    hi = m
            if lo > need * len(p) and lo > 12 and (best is None or lo > best[1] * (1.0 if kind == "L" else 1.15)):
                best = (kind, lo)
        if best:
            k, n = best
            n = max(4, n - max(1, n // 50))
            head = _mk_line(p[:n]) if k == "L" else _mk_arc(p[:n])
            tail = fit_open(p[n - 1:], tol, depth + 1)
            if len(tail) < 5:
                return [head] + tail
    return [_mk_spline(p, tol)]


def _corners(p, w, min_turn):
    """Indices of sharp corners on a closed, evenly spaced contour."""
    n = len(p)
    i = np.arange(n)
    a = p[i] - p[(i - w) % n]
    b = p[(i + w) % n] - p[i]
    t = np.abs(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1)))
    out = []
    for k in np.argsort(-t):
        if t[k] < min_turn:
            break
        if all(min((k - o) % n, (o - k) % n) > 1.6 * w for o in out):
            # a real corner turns within one window; a tight curve keeps turning outside it
            c, d = p[(k - w) % n] - p[(k - 2 * w) % n], p[(k + 2 * w) % n] - p[(k + w) % n]
            outer = abs(math.atan2(c[0] * d[1] - c[1] * d[0], c @ d))
            e, g = p[(k - w) % n] - p[(k - 3 * w) % n], p[(k + 3 * w) % n] - p[(k + w) % n]
            wide = abs(math.atan2(e[0] * g[1] - e[1] * g[0], e @ g))
            if t[k] > 0.62 * max(outer, wide * 0.85):
                out.append(int(k))
    return sorted(out)


def resample(p, step):
    p = np.asarray(p, float)
    if np.linalg.norm(p[0] - p[-1]) > 1e-9:
        p = np.r_[p, p[:1]]
    u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    n = max(12, int(u[-1] / step))
    v = np.linspace(0, u[-1], n, endpoint=False)
    return np.c_[np.interp(v, u, p[:, 0]), np.interp(v, u, p[:, 1])]


def _isect(a, u, b, v):
    M = np.array([u, -v]).T
    if abs(np.linalg.det(M)) < 0.08:
        return None
    return a + np.linalg.solve(M, b - a)[0] * u


def straight_sides(raw, px, sides=10):
    """Polygon corners when the outline is clearly straight-sided, ignoring nicks from glare or noise.
    None when it is curved or irregular."""
    import cv2
    p = resample(raw, px)
    c = (p / px).astype(np.float32)[:, None]
    for eps in (2.0, 3.0, 4.5, 6.5):
        a = cv2.approxPolyDP(c, eps, True)[:, 0].astype(float) * px
        if len(a) < 3:
            return None
        if len(a) > 2 * sides:
            continue
        lines, bowed, whole = [], 0.0, 1e-9
        for i in range(len(a)):
            u, v = a[i], a[(i + 1) % len(a)]
            n = np.linalg.norm(v - u)
            if n < 5 * px:                                    # the side of a nick, not of the shape
                continue
            d = (v - u) / n
            t, o = (p - u) @ d, (p - u) @ [-d[1], d[0]]
            m = (t > min(.06 * n, 3 * px)) & (t < n - min(.06 * n, 3 * px)) & (np.abs(o) < (eps + 1) * px)
            if m.sum() < 4:
                continue
            o0 = np.median(o[m])                              # most of the side decides where it runs
            m &= np.abs(o - o0) < max(1.5 * px, .02 * n)
            if n > 9 * px:                                    # a side that bows evenly is a curve
                s3 = [o[m & (t >= n * a / 3) & (t < n * (a + 1) / 3)] for a in range(3)]
                if all(len(x) > 1 for x in s3):
                    s3 = [float(np.median(x)) for x in s3]
                    bowed += n if abs(s3[1] - (s3[0] + s3[2]) / 2) > .45 * px else 0
            whole += n
            q = p[m]
            if len(q) < 4:
                continue
            for _ in range(4):
                k = q.mean(0)
                e = np.linalg.svd(q - k, full_matrices=False)[2][0]
                r = np.abs((q - k) @ [-e[1], e[0]])
                keep = r <= max(.4 * px, 1.6 * np.median(r))
                if keep.all() or keep.sum() < 4:
                    break
                q = q[keep]
            e = e if e @ d > 0 else -e
            if lines and abs(lines[-1][1][0] * e[1] - lines[-1][1][1] * e[0]) < .06 and abs((k - lines[-1][0]) @ [-e[1], e[0]]) < 2.5 * px:
                if n > lines[-1][2]:                          # two halves of one side
                    lines[-1] = (k, e, n)
                continue
            lines.append((k, e, n))
        if bowed > .3 * whole:
            continue
        if len(lines) > 3 and abs(lines[0][1][0] * lines[-1][1][1] - lines[0][1][1] * lines[-1][1][0]) < .06 \
                and abs((lines[0][0] - lines[-1][0]) @ [-lines[0][1][1], lines[0][1][0]]) < 2.5 * px:
            lines.pop(0 if lines[0][2] < lines[-1][2] else -1)
        if not 3 <= len(lines) <= sides:
            continue
        v = [_isect(lines[i - 1][0], lines[i - 1][1], lines[i][0], lines[i][1]) for i in range(len(lines))]
        if any(x is None for x in v):
            continue
        v = np.array(v)
        w = np.roll(v, -1, axis=0) - v
        n2 = np.maximum((w * w).sum(1), 1e-9)
        t = np.clip(((p[:, None] - v[None]) * w[None]).sum(2) / n2, 0, 1)
        d = np.linalg.norm(p[:, None] - v[None] - t[..., None] * w[None], axis=2).min(1)
        if (d < 1.1 * px).mean() > .78 and d.max() < 16 * px and np.percentile(d, 92) < 6 * px:
            return v
    return None


def fit_closed(raw, px, tol=None, clean=True):
    """Closed contour (mm) -> primitives. `px` is the size of one image pixel in mm."""
    path = _fit_closed(raw, px, tol)
    kinds = [s["t"] for s in path]
    # an "arc" that bends less than a few pixels is a straight side with a flaw; a real one bends more
    bend = [np.linalg.norm(np.array(s["p"][1]) - (np.array(s["p"][0]) + s["p"][2]) / 2) for s in path if s["t"] == "A"]
    tidy = "S" not in kinds and len(path) <= 6 and all(b > 3 * px for b in bend)
    if clean and tol is None and kinds[0] != "C" and not tidy:
        try:
            v = straight_sides(raw, px)
        except (ValueError, np.linalg.LinAlgError):
            v = None
        if v is not None:
            return _clean([{"t": "L", "p": [v[i], v[(i + 1) % len(v)]]} for i in range(len(v))], px)
    return path


def _fit_closed(raw, px, tol=None):
    tol = tol or 0.75 * px
    p = resample(raw, 0.5 * px)
    n = len(p)
    k = np.array([1, 2, 3, 2, 1]) / 9
    q = np.stack([np.convolve(np.r_[p[-2:, j], p[:, j], p[:2, j]], k, "valid") for j in (0, 1)], 1)
    err, c, r = _arc_err(q)
    if err < max(tol, 0.03 * r) and r > 1.2 * px:
        return [{"t": "C", "c": c.tolist(), "r": r}]
    w = max(3, min(9, n // 10))
    cs = _corners(q, w, math.radians(38))
    if not cs:
        # start in the middle of the flattest stretch
        W = max(4, n // 16)
        i = np.arange(n)
        a, b = q[i] - q[(i - W) % n], q[(i + W) % n] - q[i]
        s = int(np.argmin(np.abs(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1)))))
        run = np.r_[np.roll(q, -s, axis=0), q[s:s + 1]]
        path = fit_open(run, tol)
        path = _close(path, tol)
        return _clean(path, px)
    runs = []
    for i, a in enumerate(cs):
        b = cs[(i + 1) % len(cs)]
        m = (b - a) % n or n
        ix = (a + np.arange(m + 1)) % n
        cut = 5 if m > 24 else (3 if m > 12 else 1)          # blur rounds corners: ignore those pixels
        runs.append((p[ix][cut:-cut], q[a], q[b]))
    segs = [fit_open(r[0], tol) for r in runs]
    # restore the sharp corner where neighbouring pieces really meet
    ends = lambda pr: sample(pr, tol / 2)
    k = len(segs)
    for i in range(k):
        A, B = segs[i][-1], segs[(i + 1) % k][0]
        sa, sb = ends(A), ends(B)
        u, v = sa[-1] - sa[-2], sb[1] - sb[0]
        x = _isect(sa[-1], u / np.linalg.norm(u), sb[0], v / np.linalg.norm(v))
        c = runs[i][2]
        if x is None or np.linalg.norm(x - c) > 6 * px:
            x = c
        _set_end(A, 1, x)
        _set_end(B, 0, x)
    return _clean([s for g in segs for s in g], px)


def _set_end(pr, which, x):
    p = [np.asarray(q, float) for q in pr["p"]]
    if which:
        p[-1] = x
    else:
        p[0] = x
    pr["p"] = p


def _close(path, tol):
    if len(path) > 1 and path[0]["t"] == path[-1]["t"] == "L":
        path = [{"t": "L", "p": [path[-1]["p"][0], path[0]["p"][-1]]}] + path[1:-1]
    return path


def _clean(path, px):
    """Share end points exactly and square up lines that are nearly horizontal/vertical."""
    n = len(path)
    P = [[np.asarray(q, float).copy() for q in s["p"]] for s in path]
    for i in range(n):
        j = (i + 1) % n
        if n > 1:
            both = path[i]["t"], path[j]["t"]
            m = P[i][-1] if both[0] == "L" and both[1] != "L" else P[j][0] if both[1] == "L" and both[0] != "L" else (P[i][-1] + P[j][0]) / 2
            P[i][-1] = m.copy()
            P[j][0] = m.copy()
        else:
            P[0][-1] = P[0][0].copy()
    for i in range(n):
        if path[i]["t"] != "L":
            continue
        d = P[i][-1] - P[i][0]
        L = np.linalg.norm(d)
        for ax in (0, 1):
            if abs(d[ax]) < max(0.014 * L, 0.6 * px) and L > 4 * px:
                m = (P[i][0][ax] + P[i][-1][ax]) / 2
                P[i][0][ax] = P[i][-1][ax] = m
                P[(i - 1) % n][-1][ax] = m
                P[(i + 1) % n][0][ax] = m
    return straighten([{"t": s["t"], "p": [q.tolist() for q in p]} for s, p in zip(path, P)
                       if s["t"] != "L" or np.linalg.norm(p[0] - p[-1]) > 1e-6])
