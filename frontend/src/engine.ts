// Web version only: answers the same requests as the desktop server, using a background worker.
import type { Job } from './types'

export const WEB = import.meta.env.MODE === 'web'
const base = new URL('./', document.baseURI).href
let worker: Worker | null = null, n = 0
const calls = new Map<number, { ok: (v: any) => void; no: (e: Error) => void; step?: (s: string, p: number) => void }>()
const jobs = new Map<string, Job>()
const pics = new Map<string, string>()

export function startEngine(on: (s: { progress: number; ready: boolean; error: string | null }) => void) {
  worker = new Worker(new URL('./engine.worker.ts', import.meta.url), { type: 'module' })
  const fail = (error: string) => { on({ progress: 0, ready: false, error }); calls.forEach((c) => c.no(new Error(error))); calls.clear() }
  worker.onmessage = ({ data: d }) => {
    if (d.type === 'load') on({ progress: d.progress, ready: false, error: null })
    else if (d.type === 'ready') on({ progress: 1, ready: true, error: null })
    else if (d.type === 'failed') fail('The 3D engine could not start. Check the internet connection and reload the page.')
    else if (d.type === 'step') calls.get(d.n)?.step?.(d.stage, d.progress)
    else { const c = calls.get(d.n); calls.delete(d.n); d.type === 'done' ? c?.ok(d.value) : c?.no(new Error(d.error)) }
  }
  worker.onerror = () => fail('The 3D engine stopped. Reload the page. Your saved projects are safe.')
  worker.postMessage({ type: 'boot', base })
}

const ask = (m: Record<string, unknown>, step?: (s: string, p: number) => void) => new Promise<any>((ok, no) => {
  calls.set(++n, { ok, no, step })
  worker!.postMessage({ ...m, n })
})

function job(m: Record<string, unknown>, after?: (v: any) => any) {
  const id = 'j' + Math.random().toString(36).slice(2)
  const j: Job = { state: 'running', stage: 'Starting', progress: 0.02, error: null, result: null }
  jobs.set(id, j)
  ask(m, (stage, progress) => Object.assign(j, { stage, progress })).then(async (v) => { j.result = after ? await after(v) : v; j.state = 'done' })
    .catch((e) => { j.error = e.message; j.state = 'failed' })
  return id
}

async function loadPics(pid: string) {
  for (const kind of ['original', 'work', 'gray', 'edges']) {
    const b = await ask({ op: 'image', pid, kind }), k = `${pid}/${kind}`
    if (pics.has(k)) URL.revokeObjectURL(pics.get(k)!)
    if (b) pics.set(k, URL.createObjectURL(new Blob([b], { type: 'image/png' })))
  }
}
const analysed = (pid: string) => async (v: any) => { await loadPics(pid); return v }

export async function local(url: string, method: string, body: any): Promise<any> {
  const [, a, pid, act, fmt] = url.split('/'), text = body && !(body instanceof FormData) ? JSON.stringify(body) : ''
  if (a === 'system') return { sketchup: null, ai: {} }
  if (a === 'jobs') { const j = jobs.get(pid)!; if (j.state !== 'running') jobs.delete(pid); return { ...j } }
  if (a === 'mesh') return ask({ op: 'mesh', body: text })
  if (a === 'projects' && !pid) {
    if (method === 'GET') return ask({ op: 'projects' })
    const f = body.get('file') as File | null, s = body.get('sample') as string | null
    if (f && !/\.(png|jpe?g|webp)$/i.test(f.name)) throw new Error('Use a PNG, JPG or WEBP picture.')
    const name = f ? f.name.replace(/\.[^.]+$/, '') : s!.replace('_', ' ').replace(/^./, (c) => c.toUpperCase())
    const bytes = new Uint8Array(await (f ?? await (await fetch(`${base}samples/${s}.jpg`)).blob()).arrayBuffer())
    const p = await ask({ op: 'create', name, bytes })
    return { ...p, job: job({ op: 'analyse', pid: p.id }, analysed(p.id)) }
  }
  if (!act) { if (method === 'DELETE') return ask({ op: 'delete', pid }); const p = await ask({ op: 'open', pid }); await loadPics(pid); return p }
  if (act === 'analyse') return { job: job({ op: act, pid, body: text }, analysed(pid)) }
  if (act === 'generate' || act === 'validate') return { job: job({ op: act, pid, body: text }) }
  if (act === 'export') return { job: job({ op: 'export', fmt, body: text }, (v) => ({ url: URL.createObjectURL(new Blob([v.data])), file: v.file })) }
  return ask({ op: act === 'model' ? 'save' : act, pid, body: text })
}

export const picture = (pid: string, kind: string, stamp: number) => (WEB ? pics.get(`${pid}/${kind}`) ?? '' : `/api/projects/${pid}/image/${kind}?v=${stamp}`)
export const samplePicture = (k: string) => (WEB ? `${base}samples/${k}.jpg` : `/api/samples/${k}.jpg`)
export const extensionUrl = WEB ? `${base}engine/partition_forge.rbz` : '/api/extension'
