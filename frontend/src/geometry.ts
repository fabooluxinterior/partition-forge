import type { Comp, P2, Path } from './types'

const map = (path: Path, f: (p: P2) => P2, r: number): Path =>
  path.map((s) => (s.t === 'C' ? { ...s, c: f(s.c), r: s.r * r } : { ...s, p: s.p.map(f) }))

export function isLine(c: Comp) { return c.type === 'member' && c.path![0].t === 'L' }
export function lineDir(c: Comp): P2 {
  const p = (c.path![0] as { p: P2[] }).p
  const d: P2 = [p[1][0] - p[0][0], p[1][1] - p[0][1]], n = Math.hypot(...d)
  return [d[0] / n, d[1] / n]
}
/** What Width, Height and Depth mean for each kind of part, and how changing one alters it. */
export function resize(c: Comp, axis: 'w' | 'h' | 'd', value: number, size: number[]): Partial<Comp> {
  const now = size[{ w: 0, h: 1, d: 2 }[axis]], k = value / now
  if (axis === 'd') return c.type === 'sheet' ? { thickness: value }
    : { section: { ...c.section!, depth: value, width: c.section!.type === 'round' ? value : c.section!.width } }
  if (c.type === 'sheet') {
    const f = (p: P2): P2 => (axis === 'w' ? [p[0] * k, p[1]] : [p[0], p[1] * k])
    const r = Math.sqrt(k)
    const round = c.outline![0].t === 'C'
    const g = round ? (p: P2): P2 => [p[0] * k, p[1] * k] : f
    return { outline: map(c.outline!, g, round ? k : r), holes: c.holes!.map((h) => ({ ...h, path: map(h.path, g, round ? k : r) })) }
  }
  if (isLine(c)) {
    const [x, y] = lineDir(c).map(Math.abs)
    const along = axis === 'w' ? x > 0.9 : y > 0.9
    if (x <= 0.9 && y <= 0.9) return { path: map(c.path!, (p) => [p[0] * k, p[1] * k], k) }
    if (!along) return { section: { ...c.section!, width: value, depth: c.section!.type === 'round' ? value : c.section!.depth } }
    const p = (c.path![0] as { p: P2[] }).p, L = Math.hypot(p[1][0] - p[0][0], p[1][1] - p[0][1]), q = (L + value - now) / L
    return { path: map(c.path!, (a) => [a[0] * q, a[1] * q], q) }
  }
  const w = c.section!.width, q = (value - w) / (now - w)
  return { path: map(c.path!, (p) => [p[0] * q, p[1] * q], q) }
}
