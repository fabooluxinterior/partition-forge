import { useEffect, useState } from 'react'
import { Copy, Trash2 } from 'lucide-react'
import { duplicate, generate, patch, remove, setClass, useApp } from './store'
import { CLASS, type Comp, type Path } from './types'
import { isLine, resize } from './geometry'

function Num({ label, value, on, unit = 'mm', min, est, step = 1 }: { label: string; value: number; on: (v: number) => void; unit?: string; min?: number; est?: string; step?: number }) {
  const show = (v: number) => String(Math.round(v * 10) / 10)
  const [t, setT] = useState(show(value))
  const [bad, setBad] = useState(false)
  useEffect(() => { setT(show(value)); setBad(false) }, [value])
  const done = (s = t) => {
    const v = Number(s)
    if (s.trim() === '' || !Number.isFinite(v) || (min !== undefined && v < min)) { setBad(true); return }
    setBad(false)
    if (Math.abs(v - Number(show(value))) > 1e-6) on(v)
  }
  return (
    <label className="grid grid-cols-[1fr_104px] items-center gap-2 min-h-8" title={est}>
      <span>{label}{est && <span className="ml-1.5 text-[11px] text-pencil">estimate</span>}</span>
      <span className="relative">
        <input className={`field pr-8 ${est ? '!bg-pencilbg' : ''} ${bad ? '!border-bad' : ''}`} inputMode="decimal" aria-label={label} value={t} aria-invalid={bad}
          onChange={(e) => setT(e.target.value)} onBlur={() => done()}
          onKeyDown={(e) => {
            if (e.key === 'Enter') done()
            if (e.key === 'Escape') { setT(show(value)); setBad(false) }
            if (e.key === 'ArrowUp' || e.key === 'ArrowDown') { e.preventDefault(); const v = (Number(t) || 0) + (e.key === 'ArrowUp' ? 1 : -1) * step * (e.shiftKey ? 10 : 1); if (min === undefined || v >= min) { setT(show(v)); done(show(v)) } }
          }} />
        <span className="absolute right-2 top-1/2 -translate-y-1/2 text-muted text-[11px] pointer-events-none">{unit}</span></span>
      {bad && <span className="col-span-2 text-bad text-right -mt-0.5">{min !== undefined ? `Enter ${min} or more` : 'Enter a number'}</span>}
    </label>
  )
}
const Sec = ({ t, children }: { t: string; children: React.ReactNode }) => <div className="p-3 border-b border-line"><div className="h mb-1">{t}</div>{children}</div>

export default function RightPanel() {
  const { model, selected, tab, analysis } = useApp()
  const cs = model?.components.filter((c) => selected.includes(c.id)) ?? []
  return (
    <aside className="bg-panel min-h-0 overflow-y-auto">
      {tab === 'picture' || !model ? <>{analysis && <Size />}{analysis && <RegionBox />}{!analysis && <Guide />}</>
        : cs.length === 1 ? <Props key={cs[0].id} c={cs[0]} /> : cs.length > 1 ? <Many cs={cs} /> : <Overall />}
    </aside>
  )
}

const Guide = () => (
  <ol className="p-4 space-y-3 text-muted">
    {[['Upload', 'One clear picture of the partition, as front-on as you can.'], ['Check', 'Colours show what each area was read as. Correct any that are wrong.'], ['Set size', 'Enter one real measurement, such as the overall height.'], ['Generate', 'Every profile, pane and panel becomes its own editable solid.'], ['Export', 'SketchUp, STEP, DXF, GLB, OBJ or STL.']].map(([a, b], i) => (
      <li key={a} className="flex gap-3"><b className="text-ink font-semibold w-3">{i + 1}</b><span><b className="text-ink font-semibold block">{a}</b>{b}</span></li>))}
  </ol>
)

function Size() {
  const { width, height, set, analysis, model, edited, job } = useApp()
  const [x0, y0, x1, y1] = analysis!.bounds
  const ratio = (x1 - x0) / (y1 - y0)
  const w = Number(width), h = Number(height)
  const off = w && h ? Math.abs(w / h / ratio - 1) : 0
  return (
    <Sec t="Real size">
      <p className="text-muted mb-2">Enter one measurement you know. The other follows the picture.</p>
      {([['Overall width', 'width', width, h ? h * ratio : 0], ['Overall height', 'height', height, w ? w / ratio : 0]] as const).map(([l, k, v, auto]) => (
        <label key={k} className="grid grid-cols-[1fr_104px] items-center gap-2 h-8"><span>{l}</span>
          <span className="relative"><input className="field pr-8" inputMode="decimal" aria-label={l} value={v} placeholder={auto ? String(Math.round(auto)) : ''} onChange={(e) => set({ [k]: e.target.value })}
            onKeyDown={(e) => { if (e.key === 'Enter' && !edited) generate() }} />
            <span className="absolute right-2 top-1.5 text-muted text-[11px]">mm</span></span></label>))}
      {!width && !height && <p className="mt-1 text-pencil">With no measurement, the height is assumed to be 2400 mm.</p>}
      {off > 0.03 && <p className="mt-1 text-pencil">These differ from the picture's proportions by {(off * 100).toFixed(0)}%. The model will be stretched to fit both.</p>}
      <button className="btn btn-main w-full mt-3" disabled={!!job} onClick={() => { if (!edited || confirm('Generate again from the picture? Your edits to this model will be replaced.')) generate() }}>{model ? 'Generate 3D again' : 'Generate 3D'}</button>
    </Sec>
  )
}

function RegionBox() {
  const { analysis, region } = useApp()
  const r = analysis!.regions.find((x) => x.id === region)
  if (!r) return <Sec t="Correct a region"><p className="text-muted">Click any area of the picture to see what it was read as and change it.</p></Sec>
  const opts = r.kind === 'structure' ? ['auto', 'frame', 'cnc'] : ['glass', 'fluted_glass', 'open', 'metal_panel', 'wood_panel', 'stone_panel', 'ignore']
  return (
    <Sec t="Selected region">
      <div className="space-y-0.5 mt-1" role="radiogroup" aria-label="Region type">{opts.map((k) => (
        <label key={k} className={`flex items-center gap-2 h-7 px-2 rounded cursor-pointer ${r.cls === k ? 'bg-wash font-medium' : 'hover:bg-paper'}`}>
          <input type="radio" className="accent-blue" name="cls" checked={r.cls === k} onChange={() => setClass(r.id, k)} />
          <i className="w-3 h-3 rounded-[3px] border border-muted/50" style={{ background: CLASS[k].color }} />{CLASS[k].label}</label>))}</div>
      {r.reason && <p className={`mt-2 ${r.confidence < 0.6 ? 'text-pencil' : 'text-muted'}`}>Reason: {r.reason}.</p>}
    </Sec>
  )
}

function Overall() {
  const m = useApp((s) => s.model)!
  const est = m.components.filter((c) => c.visible).flatMap((c) => Object.entries(c.estimated).map(([k, v]) => `${k.replace('_', ' ')}: ${v}`))
  const uniq = [...new Set(est)]
  return <>
    <Sec t="Whole partition">
      {([['Width', m.width, m.estimated.width], ['Height', m.height, m.estimated.height]] as const).map(([l, v, e]) => (
        <div key={l} className="flex justify-between h-7 items-center" title={e}><span>{l}{e && <span className="ml-1.5 text-[11px] text-pencil">estimate</span>}</span><b className="font-semibold">{v.toFixed(0)} mm</b></div>))}
      <p className="text-muted mt-1">Click a part to edit it. Hold Ctrl to select several.</p>
    </Sec>
    <Sec t="Estimated, not seen">
      <p className="text-muted mb-1.5">A picture cannot show these. Set the real values before you fabricate.</p>
      <ul className="space-y-1.5">{uniq.map((e) => <li key={e} className="pl-2 border-l-2 border-pencil/40 first-letter:uppercase">{e}</li>)}</ul>
    </Sec></>
}

function Actions({ ids }: { ids: string[] }) {
  return <div className="flex gap-2 p-3"><button className="btn flex-1" onClick={() => duplicate(ids)}><Copy size={14} />Duplicate</button>
    <button className="btn flex-1 text-bad" onClick={() => remove(ids)}><Trash2 size={14} />Delete</button></div>
}

const mats = [
  ['metal', 'Black powder-coated metal', '#26272a', 1], ['metal', 'White powder-coated metal', '#f1f1ee', 1], ['metal', 'Grey / aluminium metal', '#8b9095', 1],
  ['metal', 'Brass / gold metal', '#b5924c', 1], ['metal', 'Copper / corten metal', '#a35c34', 1], ['metal', 'Mild steel, unpainted', '#6f7478', 1],
  ['glass', 'Clear glass', '#cfe3e4', 0.28], ['glass', 'Bronze tinted glass', '#7d6047', 0.45], ['glass', 'Grey tinted glass', '#5c6468', 0.45],
  ['fluted_glass', 'Fluted glass', '#c6dcdc', 0.55], ['glass', 'Frosted glass', '#e3eceb', 0.75], ['wood', 'Teak', '#8a5a33', 1], ['wood', 'Oak', '#c39a6b', 1], ['wood', 'Painted MDF', '#ecebe6', 1],
] as const
function MaterialBox({ cs }: { cs: Comp[] }) {
  const m = cs[0].material, ids = cs.map((c) => c.id)
  return (
    <Sec t="Material">
      <select className="field w-full" aria-label="Material" value={mats.some((x) => x[1] === m.name) ? m.name : '__'} onChange={(e) => {
        const x = mats.find((q) => q[1] === e.target.value); if (x) patch(ids, () => ({ material: { type: x[0], name: x[1], color: x[2], opacity: x[3] } })) }}>
        {!mats.some((x) => x[1] === m.name) && <option value="__">{m.name}</option>}{mats.map((x) => <option key={x[1]}>{x[1]}</option>)}</select>
      <div className="flex justify-between items-center h-8 mt-1"><span>Colour</span>
        <input type="color" aria-label="Colour" className="w-[104px] h-7 rounded border border-line bg-white p-0.5" value={m.color} onChange={(e) => patch(ids, (c) => ({ material: { ...c.material, color: e.target.value } }), 'color')} /></div>
    </Sec>)
}

function Many({ cs }: { cs: Comp[] }) {
  const ids = cs.map((c) => c.id), mem = cs.every((c) => c.type === 'member'), sh = cs.every((c) => c.type === 'sheet')
  const same = (f: (c: Comp) => number) => f(cs[0])
  return <>
    <Sec t={`${cs.length} parts selected`}>
      {mem && <><Num label="Profile width" min={2} value={same((c) => c.section!.width)} on={(v) => patch(ids, (c) => ({ section: { ...c.section!, width: v } }))} />
        <Num label="Profile depth" min={2} value={same((c) => c.section!.depth)} on={(v) => patch(ids, (c) => ({ section: { ...c.section!, depth: v }, estimated: drop(c, 'depth') }))} />
        <Num label="Wall thickness" min={0} step={0.1} value={same((c) => c.section!.wall)} on={(v) => patch(ids, (c) => ({ section: { ...c.section!, wall: v }, estimated: drop(c, 'wall') }))} /></>}
      {sh && <Num label="Thickness" min={0.5} value={same((c) => c.thickness!)} on={(v) => patch(ids, (c) => ({ thickness: v, estimated: drop(c, 'thickness') }))} />}
      {!mem && !sh && <p className="text-muted">Select parts of one kind to change their sizes together.</p>}
    </Sec><MaterialBox cs={cs} /><Actions ids={ids} /></>
}
const drop = (c: Comp, k: string) => { const { [k]: _, ...r } = c.estimated; return r }

function Props({ c }: { c: Comp }) {
  const mesh = useApp((s) => s.meshes[c.id])
  const one = (f: Partial<Comp>, tag = '') => patch([c.id], () => f, tag)
  const size = mesh?.size ?? [0, 0, 0]
  const s = c.section
  const pos = (i: number, l: string, sign = 1) => <Num label={l} value={c.position[i] * sign} est={i === 2 ? c.estimated.depth_position : undefined}
    on={(v) => { const p = [...c.position] as Comp['position']; p[i] = v * sign; one({ position: p, estimated: i === 2 ? drop(c, 'depth_position') : c.estimated }, 'pos') }} />
  const rot = (i: number, l: string) => <Num label={l} unit="°" value={c.rotation[i]} on={(v) => { const r = [...c.rotation] as Comp['rotation']; r[i] = v; one({ rotation: r }, 'rot') }} />
  const cat: Record<string, string> = { frame: 'Main frame', profile: 'Internal profile', curved: 'Curved profile', glass: 'Glass', cnc: 'CNC panel', panel: 'Solid panel', gasket: 'Glazing gasket', fitting: 'Fitting' }
  const straight = isLine(c)
  return <>
    <div className="p-3 border-b border-line">
      <input aria-label="Part name" className="w-full text-[15px] font-semibold bg-transparent rounded px-1 -ml-1 hover:bg-paper" value={c.name} onChange={(e) => one({ name: e.target.value }, 'name')} />
      <div className="flex justify-between items-center mt-1"><span className="text-muted">{cat[c.category] ?? c.category}{mesh ? `, ${weight(c, mesh.volume)}` : ''}</span>
        <label className="flex items-center gap-1.5"><input type="checkbox" className="accent-blue" checked={c.visible} onChange={(e) => one({ visible: e.target.checked })} />Visible</label></div>
      {mesh?.error && <p className="text-bad mt-1">{mesh.error}</p>}
    </div>
    <Sec t="Size">
      <Num label="Width" min={1} value={size[0]} on={(v) => one(resize(c, 'w', v, size))} />
      <Num label="Height" min={1} value={size[1]} on={(v) => one(resize(c, 'h', v, size))} />
      {c.type === 'member' ? <Num label="Depth" min={2} value={s!.depth} est={c.estimated.depth} on={(v) => one({ ...resize(c, 'd', v, size), estimated: drop(c, 'depth') })} />
        : <Num label="Thickness" min={0.5} value={c.thickness!} est={c.estimated.thickness} on={(v) => one({ thickness: v, estimated: drop(c, 'thickness') })} />}
    </Sec>
    {s && <Sec t="Profile">
      <label className="grid grid-cols-[1fr_104px] items-center gap-2 h-8" title={c.estimated.section}><span>Section{c.estimated.section && <span className="ml-1.5 text-[11px] text-pencil">estimate</span>}</span>
        <select className={`field ${c.estimated.section ? '!bg-pencilbg' : ''}`} value={s.type} onChange={(e) => { const type = e.target.value as typeof s.type; one({ section: { ...s, type, depth: type === 'round' ? s.width : s.depth, wall: type === 'flat' ? 0 : s.wall || 2 }, estimated: drop(c, 'section') }) }}>
          <option value="box">Box tube</option><option value="round">Round pipe</option><option value="flat">Solid bar</option></select></label>
      <Num label={s.type === 'round' ? 'Diameter' : 'Profile width'} min={2} value={s.width} on={(v) => one({ section: { ...s, width: v, depth: s.type === 'round' ? v : s.depth } })} />
      {s.type !== 'flat' && <Num label="Wall thickness" min={0} step={0.1} value={s.wall} est={c.estimated.wall} on={(v) => one({ section: { ...s, wall: v }, estimated: drop(c, 'wall') })} />}
      {!straight && c.path![0].t === 'C' && <Num label="Centreline radius" min={5} value={c.path![0].r} on={(v) => one({ path: [{ ...(c.path![0] as Extract<Path[0], { t: 'C' }>), r: v }] })} />}
      {c.joins.length > 0 && <p className="text-muted mt-1">Its ends follow the profiles it joins.</p>}
    </Sec>}
    {c.holes && c.holes.length > 0 && c.category !== 'gasket' && <Cutouts c={c} />}
    <Sec t="Position of centre">{pos(0, 'X, across')}{pos(2, 'Y, depth', -1)}{pos(1, 'Z, height')}</Sec>
    <Sec t="Rotation">{rot(0, 'About X')}{rot(2, 'About Y (depth)')}{rot(1, 'About Z (upright)')}</Sec>
    <MaterialBox cs={[c]} />
    <Actions ids={[c.id]} />
  </>
}

function weight(c: Comp, mm3: number) {
  const d = { glass: 2500, fluted_glass: 2500, wood: 700, rubber: 1200 }[c.material.type] ?? (c.material.name.includes('aluminium') ? 2700 : 7850)
  const kg = (mm3 / 1e9) * d
  return `about ${kg < 1 ? kg.toFixed(2) : kg.toFixed(1)} kg`
}

function Cutouts({ c }: { c: Comp }) {
  const [i, setI] = useState(0)
  const hs = c.holes!, h = hs[Math.min(i, hs.length - 1)], p = h.path[0]
  const set = (f: (p: Path) => Path) => patch([c.id], (k) => ({ holes: k.holes!.map((x) => (x.id === h.id ? { ...x, path: f(x.path) } : x)) }))
  return (
    <Sec t={`Cutouts (${hs.length})`}>
      <select className="field w-full mb-1" aria-label="Cutout" value={h.id} onChange={(e) => setI(hs.findIndex((x) => x.id === e.target.value))}>
        {hs.map((x, n) => <option key={x.id} value={x.id}>{n + 1}. {x.path[0].t === 'C' ? `Round, ${(x.path[0].r * 2).toFixed(0)} mm` : 'Shaped'}</option>)}</select>
      {p.t === 'C' && <><Num label="Diameter" min={1} value={p.r * 2} on={(v) => set(() => [{ ...p, r: v / 2 }])} />
        <Num label="Centre X" value={p.c[0]} on={(v) => set(() => [{ ...p, c: [v, p.c[1]] }])} /><Num label="Centre Z" value={p.c[1]} on={(v) => set(() => [{ ...p, c: [p.c[0], v] }])} /></>}
      <button className="btn w-full mt-1" onClick={() => patch([c.id], (k) => ({ holes: k.holes!.filter((x) => x.id !== h.id) }))}><Trash2 size={14} />Fill this cutout</button>
    </Sec>)
}
