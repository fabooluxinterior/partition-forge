import { create } from 'zustand'
import { WEB, local, startEngine } from './engine'
import type { Analysis, Comp, Job, MeshData, Model, Report, Settings } from './types'

export type View = 'iso' | 'front' | 'back' | 'left' | 'right' | 'top'
interface S {
  id: string | null; name: string; analysis: Analysis | null; settings: Settings; model: Model | null
  meshes: Record<string, MeshData>; report: Report | null; stale: boolean; edited: boolean
  past: Comp[][]; future: Comp[][]; selected: string[]; region: string | null; saved: 'saved' | 'saving' | 'unsaved'
  job: { title: string; stage: string; progress: number } | null; error: string | null; notice: string | null
  tab: 'picture' | 'model'; wire: boolean; ortho: boolean; grid: boolean; dims: boolean; overlay: number; measure: boolean
  view: { name: View; n: number }; width: string; height: string; busy: boolean
  system: { sketchup: string | null; ai: Record<string, unknown> } | null; skpHelp: string | null
  engine: { progress: number; ready: boolean; error: string | null }
  set: (p: Partial<S>) => void
}
const blank: Settings = { quad: null, straighten: 'auto', full_image: false, classes: {}, manual: [] }
export const useApp = create<S>((set) => ({
  id: null, name: '', analysis: null, settings: blank, model: null, meshes: {}, report: null, stale: false, edited: false,
  past: [], future: [], selected: [], region: null, saved: 'saved', job: null, error: null, notice: null,
  tab: 'picture', wire: false, ortho: false, grid: true, dims: true, overlay: 0, measure: false,
  view: { name: 'iso', n: 0 }, width: '', height: '', busy: false, system: null, skpHelp: null, engine: { progress: 0, ready: !WEB, error: null }, set,
}))
const get = useApp.getState
const set = (p: Partial<S>) => useApp.setState(p)

if (WEB) startEngine((engine) => set({ engine }))

export async function api<T = any>(url: string, method = 'GET', body?: unknown): Promise<T> {
  if (WEB) return local(url, method, body)
  let r: Response
  try {
    r = await fetch('/api' + url, {
      method, headers: body && !(body instanceof FormData) ? { 'Content-Type': 'application/json' } : undefined,
      body: body instanceof FormData ? body : body === undefined ? undefined : JSON.stringify(body),
    })
  } catch { throw new Error('Partition Forge is not running. Start it again and reload this page.') }
  if (!r.ok) {
    const d = await r.json().catch(() => null)
    throw new Error(typeof d?.detail === 'string' ? d.detail : 'That value was not accepted. Check it and try again.')
  }
  return r.json()
}

async function wait(job: string, title: string): Promise<any> {
  for (;;) {
    const j = await api<Job>('/jobs/' + job)
    if (j.state === 'done') { set({ job: null }); return j.result }
    if (j.state === 'failed') throw new Error(j.error ?? 'It did not finish.')
    set({ job: { title, stage: j.stage, progress: j.progress } })
    await new Promise((r) => setTimeout(r, 250))
  }
}
async function guard(f: () => Promise<void>) {
  set({ error: null, notice: null })
  try { await f() } catch (e) { set({ error: (e as Error).message, job: null }) }
}

const fresh = { model: null, meshes: {}, report: null, past: [], future: [], selected: [], region: null, stale: false, edited: false, saved: 'saved' as const }

export const upload = (file: File | null, sample?: string) => guard(async () => {
  await flush()
  const f = new FormData()
  if (file) f.append('file', file)
  if (sample) f.append('sample', sample)
  set({ job: { title: 'Reading the picture', stage: 'Uploading', progress: 0.02 } })
  const p = await api('/projects', 'POST', f)
  set({ ...fresh, id: p.id, name: p.name, analysis: null, settings: blank, tab: 'picture', width: '', height: '' })
  set({ analysis: await wait(p.job, 'Reading the picture') })
})

export const openProject = (id: string) => guard(async () => {
  await flush()
  const p = await api('/projects/' + id)
  sigs = {}
  set({
    ...fresh, id, name: p.name, analysis: p.analysis, settings: { ...blank, ...p.settings }, model: p.model, report: p.report,
    meshes: p.meshes ?? {}, tab: p.model ? 'model' : 'picture', view: { name: 'iso', n: get().view.n + 1 },
    width: p.model?.dimensions?.width?.toString() ?? '', height: p.model?.dimensions?.height?.toString() ?? '',
  })
  if (p.model) p.model.components.forEach((c: Comp) => { sigs[c.id] = sig(c, p.model.components) })
})

export const reanalyse = (patch: Partial<Settings>) => guard(async () => {
  const { id, settings, analysis } = get()
  if (!id) return
  const moved = 'quad' in patch || 'full_image' in patch || 'straighten' in patch
  const classes = moved ? {} : Object.fromEntries((analysis?.regions ?? []).filter((r) => r.reason === 'set by you').map((r) => [r.id, r.cls]))
  const s = { ...settings, ...(moved ? { manual: [] } : {}), ...patch, classes }
  set({ settings: s, region: null })
  const j = await api(`/projects/${id}/analyse`, 'POST', s)
  const a = await wait(j.job, 'Reading the picture')
  set({ ...fresh, analysis: a })
})

export const setClass = (rid: string, cls: string) => guard(async () => {
  set({ analysis: await api(`/projects/${get().id}/regions`, 'PUT', { classes: { [rid]: cls } }) })
  if (get().model) set({ notice: 'Region changed. Generate 3D again to use it.' })
})

export const generate = () => guard(async () => {
  const { id, width, height } = get()
  const n = (s: string) => (s.trim() ? Number(s) : null)
  for (const [k, v] of [['Width', n(width)], ['Height', n(height)]] as const)
    if (v !== null && !(v > 50 && v < 30000)) throw new Error(`${k} must be a number between 50 and 30000 mm.`)
  if (saveTimer) { clearTimeout(saveTimer); saveTimer = 0 }
  const j = await api(`/projects/${id}/generate`, 'POST', { width: n(width), height: n(height) })
  const r = await wait(j.job, 'Building the 3D model')
  sigs = {}
  r.model.components.forEach((c: Comp) => { sigs[c.id] = sig(c, r.model.components) })
  set({ ...fresh, model: r.model, meshes: r.meshes, report: r.report, tab: 'model', view: { name: 'iso', n: get().view.n + 1 } })
})

// ------------------------------------------------------------- editing ---
const shape = (c: Comp) => [c.type, c.path, c.section, c.outline, c.holes, c.thickness, c.mitres]
const sig = (c: Comp, all: Comp[]) => JSON.stringify([shape(c), c.joins.map((j) => {
  const o = all.find((x) => x.id === j)
  return o && [shape(o), o.position.map((v, i) => v - c.position[i]), o.rotation, c.rotation]
})])
let sigs: Record<string, string> = {}
let token = 0

async function remesh() {
  const { model } = get()
  if (!model) return
  const want = Object.fromEntries(model.components.map((c) => [c.id, sig(c, model.components)]))
  const ids = Object.keys(want).filter((k) => want[k] !== sigs[k])
  if (!ids.length) return
  const mine = ++token
  set({ busy: true })
  try {
    const m = await api<Record<string, MeshData>>('/mesh', 'POST', { model, ids })
    if (mine !== token) return
    ids.forEach((i) => { sigs[i] = want[i] })
    const bad = Object.values(m).find((x) => x.error)
    const old = get().meshes
    set({ meshes: { ...old, ...Object.fromEntries(Object.entries(m).map(([k, v]) => [k, v.error && old[k] ? { ...old[k], error: v.error } : v])) } })
    if (bad) set({ error: bad.error! })
  } catch (e) { set({ error: (e as Error).message }) }
  finally { if (mine === token) set({ busy: false }) }
}

let lastTag = '', lastT = 0
export function commit(components: Comp[], tag = '') {
  const s = get()
  if (!s.model) return
  const join = tag !== '' && tag === lastTag && Date.now() - lastT < 900         // one drag or typing burst = one undo step
  lastTag = tag; lastT = Date.now()
  set({
    model: { ...s.model, components }, past: join ? s.past : [...s.past.slice(-99), s.model.components], future: [],
    stale: true, edited: true, error: null, selected: s.selected.filter((i) => components.some((c) => c.id === i)),
  })
  remesh(); autosave()
}
export const patch = (ids: string[], f: (c: Comp) => Partial<Comp>, tag = '') =>
  commit(get().model!.components.map((c) => (ids.includes(c.id) ? { ...c, ...f(c) } : c)), tag && tag + ids.join())
export function undo() { step('past', 'future') }
export function redo() { step('future', 'past') }
function step(from: 'past' | 'future', to: 'past' | 'future') {
  const s = get()
  if (!s.model || !s[from].length) return
  const c = s[from][s[from].length - 1]
  lastTag = ''
  set({ [from]: s[from].slice(0, -1), [to]: [...s[to], s.model.components], model: { ...s.model, components: c }, stale: true, error: null,
    selected: s.selected.filter((i) => c.some((x) => x.id === i)) } as Partial<S>)
  remesh(); autosave()
}
export const remove = (ids: string[]) => commit(get().model!.components.filter((c) => !ids.includes(c.id)))
export function duplicate(ids: string[]) {
  const all = get().model!.components
  let n = Math.max(...all.map((c) => Number(c.id.slice(1)) || 0))
  const add = all.filter((c) => ids.includes(c.id)).map((c) => ({
    ...structuredClone(c), id: `c${++n}`, name: c.name + ' copy', joins: [], position: [c.position[0] + 100, c.position[1], c.position[2]] as Comp['position'],
  }))
  commit([...all, ...add]); set({ selected: add.map((c) => c.id) })
}

let saveTimer = 0
function autosave() {
  set({ saved: 'unsaved' })
  clearTimeout(saveTimer)
  saveTimer = window.setTimeout(save, 1500)
}
export async function save() {
  clearTimeout(saveTimer); saveTimer = 0
  const { id, model, name } = get()
  if (!id || !model) return
  set({ saved: 'saving' })
  try {
    await api(`/projects/${id}/model`, 'PUT', { model, name })
    if (get().model === model) set({ saved: 'saved' })
  } catch (e) { set({ saved: 'unsaved', error: 'Not saved. ' + (e as Error).message }) }
}
const flush = async () => { if (saveTimer) await save() }

export const check = () => guard(async () => {
  const { id, model } = get()
  const j = await api(`/projects/${id}/validate`, 'POST', { model })
  const report = await wait(j.job, 'Checking the model')
  set({ report, stale: get().model !== model })
})

export const exportAs = (fmt: string) => guard(async () => {
  const { id, model, name, system } = get()
  if (!model) return
  if (fmt === 'skp' && !system?.sketchup) { set({ skpHelp: '' }); return }
  await save()
  try {
    const j = await api(`/projects/${id}/export/${fmt}`, 'POST', { model, name })
    const r = await wait(j.job, fmt === 'skp' ? 'Making the SketchUp file' : `Exporting ${fmt.toUpperCase()}`)
    get_(r.url, r.file)
    if (r.not_solid?.length) set({ notice: `Saved. SketchUp could not close these parts into solids: ${r.not_solid.join(', ')}` })
  } catch (e) {
    if (fmt === 'skp') set({ job: null, skpHelp: (e as Error).message })
    else throw e
  }
})
export function get_(url: string, file = '') {
  const a = document.createElement('a')
  a.href = url; a.download = file; document.body.append(a); a.click(); a.remove()
}
