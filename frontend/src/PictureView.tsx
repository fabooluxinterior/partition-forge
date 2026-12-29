import { useEffect, useMemo, useRef, useState } from 'react'
import { reanalyse, useApp } from './store'
import { picture } from './engine'
import { CLASS, type P2 } from './types'

const layers = [['work', 'Straightened'], ['gray', 'Monochrome'], ['edges', 'Edges']] as const
export default function PictureView() {
  const s = useApp()
  const a = s.analysis
  const svg = useRef<SVGSVGElement>(null)
  const [mode, setMode] = useState<'regions' | 'corners' | 'draw'>('regions')
  const [layer, setLayer] = useState<string>('work')
  const [quad, setQuad] = useState<P2[]>([])
  const [pts, setPts] = useState<P2[]>([])
  const [cls, setCls] = useState('open')
  const [box, setBox] = useState([0, 0, 100, 100])
  const [px, setPx] = useState(1)
  const drag = useRef<{ k: number; x: number; y: number; moved: boolean } | null>(null)
  const size = !a ? [100, 100] : mode === 'corners' ? a.original_size : a.size
  const fit = () => setBox([-size[0] * 0.03, -size[1] * 0.03, size[0] * 1.06, size[1] * 1.06])
  useEffect(() => { fit(); setPts([]) }, [a?.stamp, mode])
  useEffect(() => { setMode('regions') }, [a?.stamp])
  useEffect(() => {
    const el = svg.current
    if (!el) return
    const o = new ResizeObserver(() => setPx(1 / (el.getScreenCTM()?.a || 1)))
    o.observe(el); setPx(1 / (el.getScreenCTM()?.a || 1))
    const wheel = (e: WheelEvent) => { e.preventDefault(); const [x, y] = at(e); const k = Math.exp(e.deltaY * 0.0012); setBox((b) => [x - (x - b[0]) * k, y - (y - b[1]) * k, b[2] * k, b[3] * k]) }
    el.addEventListener('wheel', wheel, { passive: false })
    return () => { o.disconnect(); el.removeEventListener('wheel', wheel) }
  }, [box, a?.stamp])
  const at = (e: { clientX: number; clientY: number }): P2 => {
    const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(svg.current!.getScreenCTM()!.inverse()); return [p.x, p.y]
  }
  const paths = useMemo(() => {
    const d = (o: P2[]) => 'M' + o.map((p) => `${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join('L') + 'Z'
    return (a?.regions ?? []).map((r) => d(r.outline) + a!.regions.filter((k) => k.parent === r.id).map((k) => d(k.outline)).join(''))
  }, [a])
  if (!a) return <div className="h-full grid place-items-center"><p className="text-muted max-w-60 text-center">Your picture and the 3D model will appear here.</p></div>
  const finish = () => { if (pts.length > 2) reanalyse({ manual: [...s.settings.manual, { points: pts, cls }] }); setPts([]); setMode('regions') }
  const corners = () => {
    const [w, h] = a.original_size
    setQuad(a.quad ?? [[w * 0.1, h * 0.1], [w * 0.9, h * 0.1], [w * 0.9, h * 0.9], [w * 0.1, h * 0.9]]); setMode('corners')
  }
  return (
    <div className="h-full flex flex-col">
      <div className="flex items-center gap-1 min-h-11 py-1.5 px-3 border-b border-line bg-panel/70 flex-wrap">
        {mode === 'regions' && <>
          {layers.map(([k, l]) => <button key={k} className="tool" aria-pressed={layer === k} onClick={() => setLayer(k)}>{l}</button>)}
          <span className="flex-1" />
          <button className="btn" onClick={corners}>Set corners</button>
          <button className="btn" onClick={() => setMode('draw')}>Draw a missing region</button>
          <label className="flex items-center gap-1.5 ml-2"><input type="checkbox" className="accent-blue" checked={s.settings.full_image} onChange={(e) => reanalyse({ full_image: e.target.checked, quad: null })} />Partition fills the picture</label></>}
        {mode === 'corners' && <><span>Drag the four points to the outer corners of the partition.</span><span className="flex-1" />
          <button className="btn" onClick={() => setMode('regions')}>Cancel</button>
          {s.settings.quad && <button className="btn" onClick={() => reanalyse({ quad: null })}>Automatic</button>}
          <button className="btn btn-main" onClick={() => reanalyse({ quad, full_image: false })}>Detect again</button></>}
        {mode === 'draw' && <><span>Click around the region.</span>
          <select className="field !w-36" aria-label="Region type" value={cls} onChange={(e) => setCls(e.target.value)}>{['open', 'glass', 'fluted_glass', 'metal_panel', 'wood_panel', 'stone_panel'].map((k) => <option key={k} value={k}>{CLASS[k].label}</option>)}</select>
          <span className="flex-1" /><button className="btn" onClick={() => setMode('regions')}>Cancel</button><button className="btn btn-main" disabled={pts.length < 3} onClick={finish}>Add region</button></>}
      </div>
      <svg ref={svg} viewBox={box.join(' ')} className={`flex-1 min-h-0 w-full touch-none ${mode === 'draw' ? 'cursor-crosshair' : ''}`} aria-label="Reference picture with detected regions"
        onPointerDown={(e) => { drag.current = { k: -1, x: e.clientX, y: e.clientY, moved: false } }}
        onPointerMove={(e) => {
          const d = drag.current; if (!d) return
          if (d.k >= 0) { const p = at(e); setQuad((q) => q.map((v, i) => (i === d.k ? p : v))); return }
          const dx = (e.clientX - d.x) * px, dy = (e.clientY - d.y) * px
          if (!d.moved && Math.hypot(e.clientX - d.x, e.clientY - d.y) < 4) return
          d.moved = true; d.x = e.clientX; d.y = e.clientY; setBox((b) => [b[0] - dx, b[1] - dy, b[2], b[3]])
        }}
        onPointerUp={(e) => { const d = drag.current; drag.current = null; if (mode === 'draw' && d && !d.moved) setPts([...pts, at(e)]) }}
        onDoubleClick={() => { if (mode !== 'draw') fit() }}>
        <image href={picture(s.id!, mode === 'corners' ? 'original' : layer, a.stamp)} width={size[0]} height={size[1]} />
        {mode !== 'corners' && a.regions.map((r, i) => (
          <path key={r.id} d={paths[i]} fillRule="evenodd" fill={CLASS[r.cls].color} fillOpacity={s.region === r.id ? 0.55 : r.cls === 'open' ? 0.06 : layer === 'work' ? 0.3 : 0.18}
            stroke={r.confidence < 0.6 ? '#c06a00' : s.region === r.id ? '#1b2328' : CLASS[r.cls].color === '#ffffff' ? '#5b6870' : CLASS[r.cls].color} strokeWidth={(s.region === r.id ? 2.5 : 1.25) * px}
            strokeDasharray={r.confidence < 0.6 ? `${5 * px} ${4 * px}` : undefined}
            className={mode === 'regions' ? 'cursor-pointer' : 'pointer-events-none'}
            onPointerUp={() => { if (mode === 'regions' && drag.current && !drag.current.moved) s.set({ region: r.id }) }}><title>{CLASS[r.cls].label}</title></path>))}
        {mode === 'draw' && pts.length > 0 && <g className="pointer-events-none"><polygon points={pts.join(' ')} fill="#1f4fd8" fillOpacity={0.25} stroke="#1f4fd8" strokeWidth={2 * px} />{pts.map((p, i) => <circle key={i} cx={p[0]} cy={p[1]} r={4 * px} fill="#1f4fd8" />)}</g>}
        {mode === 'corners' && <><polygon points={quad.join(' ')} fill="#1f4fd8" fillOpacity={0.12} stroke="#1f4fd8" strokeWidth={2 * px} />
          {quad.map((p, i) => <g key={i} className="cursor-move" onPointerDown={(e) => { e.stopPropagation(); svg.current!.setPointerCapture(e.pointerId); drag.current = { k: i, x: 0, y: 0, moved: true } }}>
            <circle cx={p[0]} cy={p[1]} r={16 * px} fill="#1f4fd8" fillOpacity={0.2} /><circle cx={p[0]} cy={p[1]} r={4 * px} fill="#fff" stroke="#1f4fd8" strokeWidth={2 * px} /></g>)}</>}
      </svg>
    </div>
  )
}
