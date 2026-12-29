// Small OpenCascade kernel for the browser. Python (build123d.py) calls these by handle.
import * as R from 'replicad'

export function makeKernel(oc) {
  R.setOC(oc)
  const store = new Map()
  let n = 0
  const put = (s) => { store.set(++n, s); return n }
  const get = (h) => store.get(h)
  const arr = (p) => (p.toJs ? p.toJs() : p)
  const V = (p) => arr(p)
  const spline = (pts) => {
    // through every point, ends included; the ends are what neighbouring edges are joined to
    for (const tolerance of [1e-3, 1e-2, .05]) {
      try {
        const e = R.makeBSplineApproximation(pts, { tolerance, degMin: 3, degMax: 5 })
        const near = (a, b) => Math.hypot(a.x - b[0], a.y - b[1], a.z - b[2]) < 1e-5
        if (near(e.startPoint, pts[0]) && near(e.endPoint, pts[pts.length - 1])) return e
      } catch { /* try a looser fit */ }
    }
    throw new Error('spline could not be fitted')
  }
  const edgeKind = (e) => e.geomType
  return {
    line: (a, b) => put(R.makeLine(V(a), V(b))),
    arc: (a, b, c) => put(R.makeThreePointArc(V(a), V(b), V(c))),
    circle: (r, c, z) => put(R.makeCircle(r, V(c), V(z))),
    spline: (p) => put(spline(arr(p))),
    wire: (es) => put(R.assembleWire(arr(es).map(get))),
    face: (w, hs) => { const f = R.makeFace(get(w)), h = arr(hs).map(get); return put(h.length ? R.addHolesInFace(f, h) : f) },
    extrude: (f, v) => put(R.basicFaceExtrusion(get(f), new R.Vector(V(v)))),
    revolve: (f, deg, o, d) => put(R.revolution(get(f), V(o), V(d), deg)),
    torus: (a, b, c, z) => put(R.cast(new oc.BRepPrimAPI_MakeTorus(R.makeAx2(V(c), V(z)), a, b).Shape())),
    box: (a, b, c) => put(R.makeBox([0, 0, 0], [a, b, c])),
    sweep: (w, spine) => put(R.genericSweep(get(w), get(spine), {})),
    wireOfEdge: (e) => put(R.assembleWire([get(e)])),
    cut: (a, bs) => { let s = get(a); for (const b of arr(bs)) s = s.cut(get(b), { simplify: true }); return put(s) },
    common: (a, b) => put(get(a).intersect(get(b))),
    moved: (h, m) => {
      const t = new oc.gp_Trsf(); t.SetValues(...arr(m))
      return put(R.cast(get(h).wrapped.Moved(new oc.TopLoc_Location(t), false)))
    },
    solids: (h) => get(h).solids.map(put),
    volume: (h) => R.measureVolume(get(h)),
    distance: (a, b) => R.measureDistanceBetween(get(a), get(b)),
    valid: (h) => { const s = get(h).wrapped; const c = new oc.BRepCheck_Analyzer(s, true, false, false); const v = c.IsValid(s); c.delete(); return v },
    mesh: (h, tol, ang) => {
      const m = get(h).mesh({ tolerance: tol, angularTolerance: ang })
      return { v: Float64Array.from(m.vertices), t: Int32Array.from(m.triangles) }
    },
    edges: (h) => get(h).edges.map((e) => ({ h: put(e), line: edgeKind(e) === 'LINE', length: e.length })),
    positions: (h, us) => { const e = get(h); return arr(us).map((u) => { const p = e.pointAt(u); return [p.x, p.y, p.z] }) },
    step: (parts) => {                                        // exportSTEP hands back a Blob; take its bytes directly
      const B = globalThis.Blob
      let data
      globalThis.Blob = class { constructor(p) { data = p[0] } }
      try {
        R.exportSTEP(arr(parts).map((p) => ({ shape: R.makeCompound(p.h.map(get)), name: p.name, color: p.color, alpha: p.alpha })), { unit: 'MM', modelUnit: 'MM' })
      } finally { globalThis.Blob = B }
      return typeof data === 'string' ? new TextEncoder().encode(data) : new Uint8Array(data)
    },
    free: (h) => { store.delete(h) },
    count: () => store.size,
  }
}
