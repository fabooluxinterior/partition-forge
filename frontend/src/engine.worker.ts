/// <reference lib="webworker" />
import init from 'replicad-opencascadejs'
import occWasm from 'replicad-opencascadejs/wasm?url'
// @ts-ignore plain JavaScript shared with the tests
import { makeKernel } from '../../web/kernel.js'

const OCC = 22942327
let py: any, web: any
let base = ''
const say = (m: unknown, t: Transferable[] = []) => (self as any).postMessage(m, t)

/** Engine files are kept in the browser after the first visit, so later starts need no download. */
async function useCache(version: string, sizes: Record<string, number>) {
  const total = OCC + Object.values(sizes).reduce((a, b) => a + b, 0)
  let got = 0
  const real = self.fetch.bind(self)
  const cache = await caches.open('partition-forge-' + version).catch(() => null)
  for (const k of await caches.keys().catch(() => [] as string[])) if (k.startsWith('partition-forge-') && !k.endsWith(version)) caches.delete(k)
  self.fetch = async (input: RequestInfo | URL, o?: RequestInit) => {
    const url = new URL(input instanceof Request ? input.url : String(input), self.location.href)
    const name = url.href.startsWith(base + 'engine/') ? url.href.slice((base + 'engine/').length) : url.href.includes('replicad_single') ? 'occ' : ''
    if (!name) return real(input, o)
    let r = await cache?.match(url.href)
    if (!r) {
      r = await real(url.href)
      if (!r.ok) throw new Error(`${name} could not be downloaded (${r.status})`)
      const b = await r.arrayBuffer(), h = { 'Content-Type': url.pathname.endsWith('.wasm') ? 'application/wasm' : r.headers.get('Content-Type') ?? '' }
      r = new Response(b, { headers: h })
      await cache?.put(url.href, r.clone()).catch(() => {})
    }
    got += name === 'occ' ? OCC : sizes[name] ?? 0
    say({ type: 'load', progress: Math.min(0.95, (got / total) * 0.95) })
    return r
  }
}

async function boot(root: string) {
  base = root
  const man = await (await fetch(base + 'engine/manifest.json', { cache: 'no-cache' })).json()
  await useCache(man.version, man.files)
  const { loadPyodide } = await import(/* @vite-ignore */ base + 'engine/py/pyodide.mjs')
  const occ = fetch(occWasm).then((r) => r.arrayBuffer()).then((wasmBinary) => init({ wasmBinary, print: () => {} }))
  py = await loadPyodide({ indexURL: base + 'engine/py/', stdout: () => {}, stderr: (s: string) => console.warn(s) })
  await py.loadPackage(['numpy', 'scipy', 'opencv-python', 'scikit-image', 'shapely', 'fonttools', 'pyparsing', 'typing-extensions'], { messageCallback() {} })
  py.registerJsModule('occ_kernel', makeKernel(await occ))
  py.unpackArchive(await (await fetch(base + 'engine/app.zip')).arrayBuffer(), 'zip', { extractDir: '/app' })
  py.FS.mkdirTree('/app/data')
  try { py.FS.mount(py.FS.filesystems.IDBFS, {}, '/app/data'); await sync(true) } catch { /* private window: work without saving */ }
  py.runPython(`import os, sys\nos.environ['P2S_ROOT'] = '/app'\nsys.path.insert(0, '/app')`)
  web = py.pyimport('web')
  say({ type: 'ready' })
}
const sync = (load: boolean) => new Promise<void>((ok, no) => py.FS.syncfs(load, (e: unknown) => (e ? no(e) : ok())))

function run(fn: any, ...a: unknown[]) {
  const r = web.safe(fn, ...a), [state, value] = r
  r.destroy()
  if (state !== 'ok') throw new Error(value)
  return value
}

let queue: Promise<unknown> = Promise.resolve()
const ready = new Promise<void>((ok, no) => {
  self.addEventListener('message', (e) => { if (e.data.type === 'boot') boot(e.data.base).then(ok, (x) => { say({ type: 'failed', error: String(x?.message ?? x) }); no(x) }) })
})
ready.catch(() => {})
self.addEventListener('message', (e) => {
  const { n, op, pid, body, name, bytes, kind, fmt } = e.data
  if (!op) return
  queue = queue.then(async () => {
    try {
      await ready
      const step = (stage: string, progress: number) => say({ type: 'step', n, stage, progress })
      if (op === 'image') {
        const v = run(web.image, pid, kind), b = v ? v.toJs() : null
        v?.destroy(); say({ type: 'done', n, value: b }, b ? [b.buffer] : [])
      } else if (op === 'create') {
        const v = run(web.create, name, bytes), o = v.toJs({ dict_converter: Object.fromEntries })
        v.destroy(); await sync(false).catch(() => {}); say({ type: 'done', n, value: o })
      } else if (op === 'export') {
        const v = run(web.export, fmt, body, step), [file, data] = v.toJs()
        v.destroy(); say({ type: 'done', n, value: { file, data } })
      } else {
        const v = run(web.call, op, pid ?? '', body ?? '', step)
        if (!['projects', 'mesh', 'open'].includes(op)) await sync(false).catch(() => {})
        say({ type: 'done', n, value: JSON.parse(v) })
      }
    } catch (x) { say({ type: 'error', n, error: (x as Error).message }) }
  })
})
