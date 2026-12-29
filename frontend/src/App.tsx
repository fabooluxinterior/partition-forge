import { Component, useEffect, lazy, Suspense, type ReactNode } from 'react'
import { X } from 'lucide-react'
import TopBar from './TopBar'
import LeftPanel from './LeftPanel'
import RightPanel from './RightPanel'
import PictureView from './PictureView'
import SkpHelp from './SkpHelp'
import { api, duplicate, patch, redo, remove, undo, useApp, save } from './store'
const Viewport = lazy(() => import('./Viewport'))

/** Keeps the rest of the app usable (editing, export) when the 3D view cannot run. */
class ViewGuard extends Component<{ children: ReactNode }, { bad: boolean }> {
  state = { bad: false }
  static getDerivedStateFromError() { return { bad: true } }
  render() {
    return this.state.bad ? (
      <div role="alert" className="h-full grid place-items-center"><div className="max-w-80 text-center">
        <p className="font-semibold text-[14px]">The 3D view cannot start in this browser</p>
        <p className="text-muted mt-1">Turn on graphics acceleration in the browser settings and reload, or use another browser. Your model is built: you can still edit and export it.</p>
      </div></div>) : this.props.children
  }
}

export default function App() {
  const s = useApp()
  useEffect(() => { api('/system').then((system) => s.set({ system })).catch((e) => s.set({ error: e.message })) }, [])
  useEffect(() => {
    const k = (e: KeyboardEvent) => {
      const a = useApp.getState()
      if ((e.ctrlKey || e.metaKey) && e.key === 's') { e.preventDefault(); save(); return }
      if ((e.target as HTMLElement).matches('input,select,textarea') || !a.model || a.tab !== 'model') return
      const mod = e.ctrlKey || e.metaKey, key = e.key.toLowerCase()
      if (mod && key === 'z') { e.preventDefault(); e.shiftKey ? redo() : undo() }
      else if (mod && key === 'y') { e.preventDefault(); redo() }
      else if (mod && key === 'd' && a.selected.length) { e.preventDefault(); duplicate(a.selected) }
      else if (mod) return
      else if ((key === 'delete' || key === 'backspace') && a.selected.length) remove(a.selected)
      else if (key === 'h' && a.selected.length) patch(a.selected, (c) => ({ visible: !c.visible }))
      else if (key === 'f') a.set({ view: { name: a.view.name, n: a.view.n + 1 } })
      else if (key === 'escape') a.set({ selected: [], measure: false })
    }
    const leave = (e: BeforeUnloadEvent) => { if (useApp.getState().saved !== 'saved') e.preventDefault() }
    window.addEventListener('keydown', k); window.addEventListener('beforeunload', leave)
    return () => { window.removeEventListener('keydown', k); window.removeEventListener('beforeunload', leave) }
  }, [])
  return (
    <div className="h-full grid grid-cols-[minmax(0,1fr)] grid-rows-[auto_1fr] min-w-[1000px]">
      <TopBar />
      <main className="grid grid-cols-[272px_minmax(0,1fr)_292px] min-h-0">
        <LeftPanel />
        <section className="relative min-w-0 min-h-0 border-x border-line">
          {s.tab === 'model' && s.model ? <ViewGuard><Suspense fallback={null}><Viewport /></Suspense></ViewGuard> : <PictureView />}
          {s.job && (
            <div className="absolute inset-0 bg-paper/70 grid place-items-center z-30" role="status">
              <div className="w-80 bg-panel border border-line rounded-lg p-4 shadow-lg">
                <div className="font-semibold text-[14px]">{s.job.title}</div>
                <div className="text-muted mt-0.5 mb-3">{s.job.stage}</div>
                <div className="h-1.5 bg-line rounded-full overflow-hidden"><div className="h-full bg-blue transition-[width] duration-300" style={{ width: `${s.job.progress * 100}%` }} /></div>
              </div>
            </div>
          )}
          {(s.error || s.notice) && (
            <div role="alert" className={`absolute left-1/2 -translate-x-1/2 bottom-4 z-40 max-w-[85%] flex gap-3 items-start rounded-md px-3 py-2 text-white shadow-lg ${s.error ? 'bg-bad' : 'bg-ink'}`}>
              <span>{s.error ?? s.notice}</span>
              <button aria-label="Dismiss message" onClick={() => s.set({ error: null, notice: null })}><X size={15} /></button>
            </div>
          )}
        </section>
        <RightPanel />
      </main>
      {s.skpHelp !== null && <SkpHelp />}
    </div>
  )
}
