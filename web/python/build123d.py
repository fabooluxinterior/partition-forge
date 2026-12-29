"""The part of build123d that Partition Forge uses, on the browser build of OpenCascade.

Only in the web version. The desktop version uses the real build123d package, so the
geometry code in p2s/cad is identical in both.
"""
import math
import numpy as np
import occ_kernel as K                                        # web/kernel.js, registered by the worker
from pyodide.ffi import to_js
from js import Object


def _js(v):
    return to_js(v, dict_converter=Object.fromEntries)


class Vector:
    def __init__(s, x=0.0, y=0.0, z=0.0):
        if isinstance(x, (tuple, list, np.ndarray)):
            x, y, z = x
        elif isinstance(x, Vector):
            x, y, z = x
        s.X, s.Y, s.Z = float(x), float(y), float(z)

    def __iter__(s): return iter((s.X, s.Y, s.Z))


def _p(v): return _js([float(q) for q in Vector(v)])


class Location:
    def __init__(s, pos=(0, 0, 0), rot=(0, 0, 0), m=None):
        if m is None:
            from scipy.spatial.transform import Rotation
            m = np.eye(4)
            m[:3, :3] = Rotation.from_euler("XYZ", rot, degrees=True).as_matrix()
            m[:3, 3] = list(Vector(pos))
        s.m = m

    def __mul__(s, o): return Location(m=s.m @ o.m)
    def inverse(s): return Location(m=np.linalg.inv(s.m))


def Pos(x, y, z): return Location((x, y, z))


class Plane:
    def __init__(s, origin=(0, 0, 0), x_dir=None, z_dir=(0, 0, 1)):
        s.o, z = Vector(origin), np.array(list(Vector(z_dir)), float)
        s.z = z / np.linalg.norm(z)
        x = np.array(list(Vector(x_dir)), float) if x_dir is not None else np.cross([0, 1, 0] if abs(s.z[1]) < .9 else [1, 0, 0], s.z)
        x = x - s.z * (x @ s.z)
        s.x = x / np.linalg.norm(x)

    @property
    def location(s):
        m = np.eye(4)
        m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = s.x, np.cross(s.z, s.x), s.z, list(s.o)
        return Location(m=m)


class Axis:
    def __init__(s, o, d): s.o, s.d = Vector(o), Vector(d)


class _Box:
    def __init__(s, lo, hi): s.min, s.max = Vector(*lo), Vector(*hi)


class Shape:
    def __init__(s, h): s.h = h

    def __del__(s):
        try:
            K.free(s.h)
        except Exception:
            pass


class Edge(Shape):
    make_line = staticmethod(lambda a, b: Edge(K.line(_p(a), _p(b))))
    make_three_point_arc = staticmethod(lambda a, b, c: Edge(K.arc(_p(a), _p(b), _p(c))))
    make_circle = staticmethod(lambda r, pl: Edge(K.circle(r, _p(pl.o), _p(pl.z))))
    make_spline = staticmethod(lambda ps: Edge(K.spline(_js([[float(q) for q in Vector(p)] for p in ps]))))
    geom_type, length = "OTHER", 0.0

    def positions(s, us): return [Vector(*p) for p in K.positions(s.h, _js([float(u) for u in us])).to_py()]


class Wire(Shape):
    def __init__(s, edges):
        s.h = K.wire(_js([e.h for e in edges]))


class Face(Shape):
    def __init__(s, outer, inner=()):
        s.w, s.h = outer, K.face(outer.h, _js([w.h for w in inner]))


class Solid(Shape):
    @staticmethod
    def extrude(f, v): return Solid(K.extrude(f.h, _p(v)))
    @staticmethod
    def revolve(f, deg, ax): return Solid(K.revolve(f.h, float(deg), _p(ax.o), _p(ax.d)))
    @staticmethod
    def make_torus(a, b, pl): return Solid(K.torus(float(a), float(b), _p(pl.o), _p(pl.z)))
    @staticmethod
    def make_box(a, b, c): return Solid(K.box(float(a), float(b), float(c)))
    @staticmethod
    def sweep(f, spine): return Solid(K.sweep(f.w.h, spine.h))

    def moved(s, l): return Solid(K.moved(s.h, _js([float(v) for v in l.m[:3].ravel()])))
    def cut(s, *o): return Solid(K.cut(s.h, _js([q.h for q in o])))
    def intersect(s, o): return Solid(K.common(s.h, o.h))
    def solids(s): return [Solid(h) for h in K.solids(s.h)]
    def distance_to(s, o): return K.distance(s.h, o.h)
    @property
    def volume(s): return K.volume(s.h)
    @property
    def is_valid(s): return K.valid(s.h)

    def _mesh(s, tol, ang):
        m = K.mesh(s.h, tol, ang)
        return np.array(m.v.to_py(), float).reshape(-1, 3), np.array(m.t.to_py(), int).reshape(-1, 3)

    def tessellate(s, tol, ang=.1):
        v, t = s._mesh(tol, ang)
        return [Vector(*p) for p in v], t.tolist()

    def bounding_box(s):
        v, _ = s._mesh(.1, .1)
        return _Box(v.min(0), v.max(0))

    def edges(s):
        out = []
        for e in K.edges(s.h):
            q = Edge(e.h)
            q.length, q.geom_type = e.length, "LINE" if e.line else "OTHER"
            out.append(q)
        return out
