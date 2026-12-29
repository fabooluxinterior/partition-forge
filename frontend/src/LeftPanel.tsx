import { useEffect, useRef, useState } from 'react'
import { ChevronRight, Eye, EyeOff, Trash2, Upload, Focus } from 'lucide-react'
import { api, check, commit, openProject, patch, upload, useApp } from './store'
import { WEB, picture, samplePicture } from './engine'
import { CLASS, type Comp } from './types'

const samples = [['metal_partition', 'Metal'], ['glass_partition', 'Glass'], ['cnc_partition', 'CNC']]
export default function LeftPanel() {
  const s = useApp()
  const input = useRef<HTMLInputElement>(null)
  const [over, setOver] = useState(false)
  const take = (f?: File | null) => { if (f) upload(f) }
  return (
    <aside className="bg-panel min-h-0 overflow-y-auto flex flex-col">
      <div className="p-3 border-b border-line">
        <input ref={input} type="file" accept=".png,.jpg,.jpeg,.webp" hidden onChange={(e) => { take(e.target.files?.[0]); e.target.value = '' }} />
        <button onClick={() => input.current?.click()} disabled={!!s.job}
          onDragOver={(e) => { e.preventDefault(); setOver(true) }} onDragLeave={() => setOver(false)}
          onDrop={(e) => { e.preventDefault(); setOver(false); take(e.dataTransfer.files[0]) }}
          className={`w-full rounded-md border border-dashed ${s.id ? 'py-2.5' : 'py-7'} px-3 ${over ? 'border-blue bg-wash' : 'border-muted/60 hover:border-blue hover:bg-wash/50'}`}>
          <span className="flex items-center justify-center gap-2 font-semibold"><Upload size={15} />{s.id ? 'Upload another picture' : 'Upload partition picture'}</span>
          {!s.id && <span className="block text-muted mt-1">Drop it here or click. PNG, JPG or WEBP.</span>}
        </button>
        {WEB && !s.engine.ready && <Engine />}
        {!s.id && <Start />}
        {s.id && <Status />}
      </div>
      {s.model ? <Tree /> : s.analysis ? <Regions /> : null}
    </aside>
  )
}

function Engine() {
  const e = useApp((s) => s.engine)
  if (e.error) return <p role="alert" className="mt-3 rounded-md bg-pencilbg text-pencil p-2">{e.error}</p>
  return (
    <div className="mt-3" role="progressbar" aria-label="Loading the 3D engine" aria-valuenow={Math.round(e.progress * 100)}>
      <div className="flex justify-between"><span>Loading the 3D engine</span><span className="text-muted">{Math.round(e.progress * 100)}%</span></div>
      <div className="h-1.5 mt-1 bg-line rounded-full overflow-hidden"><div className="h-full bg-blue transition-[width]" style={{ width: `${e.progress * 100}%` }} /></div>
      <p className="text-muted mt-1">About 80 MB on the first visit, then it starts from this browser. Your pictures never leave this device.</p>
    </div>
  )
}

function Start() {
  const ready = useApp((s) => s.engine.ready)
  const [list, setList] = useState<{ id: string; name: string }[]>([])
  useEffect(() => { api('/projects').then(setList).catch(() => {}) }, [ready])
  return <>
    <div className="h mt-4 mb-1.5">Try an example</div>
    <div className="grid grid-cols-3 gap-1.5">{samples.map(([k, l]) => (
      <button key={k} disabled={!!useApp.getState().job} onClick={() => upload(null, k)} className="rounded border border-line hover:border-blue overflow-hidden">
        <img src={samplePicture(k)} alt="" className="h-16 w-full object-cover" /><span className="block py-1">{l}</span></button>))}</div>
    {list.length > 0 && <><div className="h mt-4 mb-1">Your projects</div>
      <ul>{list.slice(0, 30).map((p) => (
        <li key={p.id} className="group flex items-center gap-1">
          <button className="flex-1 min-w-0 truncate text-left py-1.5 px-1.5 rounded hover:bg-paper" onClick={() => openProject(p.id)}>{p.name}</button>
          <button className="tool !h-7 !min-w-7 !px-1 opacity-0 group-hover:opacity-100 focus:opacity-100" aria-label={`Delete ${p.name}`}
            onClick={async () => { if (confirm(`Delete "${p.name}"? This cannot be undone.`)) { await api('/projects/' + p.id, 'DELETE'); setList(list.filter((x) => x.id !== p.id)) } }}><Trash2 size={13} /></button>
        </li>))}</ul></>}
  </>
}

function Status() {
  const s = useApp()
  const a = s.analysis, r = s.report
  const rows: [string, string, 'ok' | 'warn' | 'off'][] = [
    ['Background removed', a ? a.method : '', a ? (a.confidence < 0.6 ? 'warn' : 'ok') : 'off'],
    ['View straightened', a ? (a.straightened ? 'angled photo corrected' : 'already straight') : '', a ? 'ok' : 'off'],
    ['Parts traced', a ? `${a.regions.length} regions` : '', a ? 'ok' : 'off'],
    ['3D parts built', s.model ? `${s.model.components.length}` : '', s.model ? 'ok' : 'off'],
  ]
  return (
    <div className="mt-3">
      <div className="flex gap-2.5">
        <button className="shrink-0" onClick={() => s.set({ tab: 'picture' })} aria-label="Show picture">
          {a && <img key={a.stamp} src={picture(s.id!, 'original', a.stamp)} alt="Your reference" className="w-16 h-20 object-cover rounded border border-line" />}</button>
        <div className="min-w-0 flex-1">
          <input aria-label="Project name" className="w-full font-semibold bg-transparent rounded px-1 -ml-1 hover:bg-paper" value={s.name} onChange={(e) => s.set({ name: e.target.value, saved: s.model ? 'unsaved' : s.saved })} />
          <ul className="mt-0.5">{rows.map(([l, v, k]) => (
            <li key={l} className="flex items-baseline gap-1.5 leading-[18px]">
              <span className={`w-1.5 h-1.5 rounded-full shrink-0 -translate-y-px ${k === 'ok' ? 'bg-good' : k === 'warn' ? 'bg-pencil' : 'bg-line'}`} />
              <span className={k === 'off' ? 'text-muted' : ''} title={v}>{l}</span></li>))}</ul>
        </div>
      </div>
      {r && <div className="mt-2.5 rounded-md border border-line p-2">
        <div className="flex justify-between items-center"><span className="h">Model check</span>
          <button className="text-blue font-medium hover:underline" onClick={check}>{s.stale ? 'Check edits' : 'Check again'}</button></div>
        {s.stale && <div className="text-pencil">You have edited the model since this check.</div>}
        <div>{r.watertight} of {r.solids} parts are closed solids</div>
        {r.match && <div title={`Largest gap ${r.match.max_mm.toFixed(1)} mm. One picture pixel is ${r.match.px_mm.toFixed(1)} mm.`}>
          Matches the traced picture {(r.match.iou * 100).toFixed(1)}%, edges within {r.match.p95_mm.toFixed(1)} mm</div>}
        {r.issues.slice(0, 6).map((i, k) => (
          <button key={k} className={`block text-left mt-1 hover:underline ${i.level === 'error' ? 'text-bad' : 'text-pencil'}`} onClick={() => s.set({ selected: i.ids, tab: 'model' })}>{i.message}</button>))}
      </div>}
      {[...(a?.warnings ?? []), ...(s.model?.notes ?? [])].map((w) => <p key={w} className="mt-2 rounded-md bg-pencilbg text-pencil p-2">{w}</p>)}
    </div>
  )
}

function Regions() {
  const { analysis, region, set } = useApp()
  return (
    <div className="p-3"><div className="h mb-1">Detected regions</div>
      <ul>{analysis!.regions.map((r) => (
        <li key={r.id}><button aria-pressed={region === r.id} onClick={() => set({ region: r.id, tab: 'picture' })}
          className={`w-full flex items-center gap-2 px-1.5 h-7 rounded text-left ${region === r.id ? 'bg-wash' : 'hover:bg-paper'} ${r.parent ? 'pl-4' : ''}`}>
          <i className="w-3 h-3 rounded-[3px] border border-muted/50 shrink-0" style={{ background: CLASS[r.cls].color }} />
          <span className="truncate flex-1">{CLASS[r.cls].label}</span>
          {r.confidence < 0.6 && <span className="text-pencil">check</span>}</button></li>))}</ul></div>
  )
}

function Tree() {
  const { model, selected, set } = useApp()
  const all = model!.components
  const groups = [...new Set(all.map((c) => c.group))]
  const [shut, setShut] = useState<Record<string, boolean>>({ 'Glazing gaskets': true })
  const pick = (c: Comp, e: React.MouseEvent) => set({
    tab: 'model', selected: e.ctrlKey || e.metaKey || e.shiftKey ? (selected.includes(c.id) ? selected.filter((i) => i !== c.id) : [...selected, c.id]) : [c.id] })
  const hidden = all.some((c) => !c.visible)
  const show = (ids: string[], v: boolean) => patch(ids, () => ({ visible: v }))
  return (
    <div className="p-3">
      <div className="flex justify-between items-center mb-1 h-6"><span className="h">Parts</span>
        <span className="flex">
          {selected.length > 0 && <button className="tool !h-6 !px-1.5" title="Hide everything else" onClick={() => commit(all.map((c) => ({ ...c, visible: selected.includes(c.id) })))}><Focus size={13} />Isolate</button>}
          {hidden && <button className="tool !h-6 !px-1.5" onClick={() => commit(all.map((c) => ({ ...c, visible: true })))}>Show all</button>}</span></div>
      {groups.map((g) => {
        const cs = all.filter((c) => c.group === g), on = cs.some((c) => c.visible)
        return <div key={g} className="mb-0.5">
          <div className="group flex items-center h-7">
            <button className="flex-1 flex items-center gap-1 font-medium text-left" aria-expanded={!shut[g]} onClick={() => setShut({ ...shut, [g]: !shut[g] })}>
              <ChevronRight size={13} className={`transition-transform ${shut[g] ? '' : 'rotate-90'}`} />{g}<span className="text-muted font-normal">{cs.length}</span></button>
            <button className="p-1 text-muted hover:text-ink" aria-label={`${on ? 'Hide' : 'Show'} ${g}`} onClick={() => show(cs.map((c) => c.id), !on)}>{on ? <Eye size={14} /> : <EyeOff size={14} />}</button>
          </div>
          {!shut[g] && <ul>{cs.map((c) => (
            <li key={c.id} className={`flex items-center rounded pl-4 ${selected.includes(c.id) ? 'bg-wash' : 'hover:bg-paper'} ${c.visible ? '' : 'text-muted'}`}>
              <button className="flex-1 min-w-0 flex items-center gap-2 h-7 text-left" onClick={(e) => pick(c, e)}>
                <i className="w-3 h-3 rounded-[3px] border border-ink/20 shrink-0" style={{ background: c.material.color }} />
                <span className="truncate">{c.name}</span>
                {c.holes && c.holes.length > 1 && <span className="text-muted shrink-0">{c.holes.length} cutouts</span>}</button>
              <button className="p-1 text-muted hover:text-ink" aria-label={`${c.visible ? 'Hide' : 'Show'} ${c.name}`} onClick={() => show([c.id], !c.visible)}>{c.visible ? <Eye size={14} /> : <EyeOff size={14} />}</button>
            </li>))}</ul>}
        </div>
      })}
    </div>
  )
}
