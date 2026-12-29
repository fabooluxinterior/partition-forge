import { useEffect, useRef, useState } from 'react'
import { Box, ChevronDown, Image as Img, Redo2, Undo2, Grid3x3, Ruler, Maximize, Boxes, MoveHorizontal, Layers2 } from 'lucide-react'
import { exportAs, generate, redo, save, undo, useApp, type View } from './store'

const views: [View, string][] = [['iso', '3D'], ['front', 'Front'], ['back', 'Back'], ['left', 'Left'], ['right', 'Right'], ['top', 'Top']]
export default function TopBar() {
  const s = useApp()
  const [open, setOpen] = useState(false)
  const menu = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const f = (e: MouseEvent) => { if (!menu.current?.contains(e.target as Node)) setOpen(false) }
    window.addEventListener('mousedown', f); return () => window.removeEventListener('mousedown', f)
  }, [])
  const m = !!s.model, three = m && s.tab === 'model'
  const go = () => { if (!s.edited || confirm('Generate again from the picture? Your edits to this model will be replaced.')) generate() }
  return (
    <header className="flex flex-wrap items-center gap-1 min-h-12 py-2 px-3 bg-panel border-b border-line">
      <div className="flex items-center gap-2 font-semibold text-[15px] w-[250px] shrink-0">
        <svg width="20" height="20" viewBox="0 0 16 16" aria-hidden><path d="M1 1h14v14H1zM3 3v10h4V3zm6 0v4h4V3zm0 6v4h4V9z" fill="#1f4fd8" fillRule="evenodd" /></svg>
        Partition Forge
      </div>
      <button className={`btn ${m ? '' : 'btn-main'}`} disabled={!s.analysis || !!s.job} onClick={go}><Box size={15} />{m ? 'Generate again' : 'Generate 3D'}</button>
      <button className="tool" aria-label="Undo" title="Undo (Ctrl+Z)" disabled={!s.past.length} onClick={undo}><Undo2 size={16} /></button>
      <button className="tool" aria-label="Redo" title="Redo (Ctrl+Y)" disabled={!s.future.length} onClick={redo}><Redo2 size={16} /></button>
      <div className="flex mx-2 p-0.5 rounded-md bg-paper">
        {([['picture', 'Picture', Img], ['model', 'Model', Boxes]] as const).map(([k, l, I]) => (
          <button key={k} disabled={k === 'model' && !m} aria-pressed={s.tab === k} onClick={() => s.set({ tab: k })}
            className={`flex items-center gap-1.5 h-7 px-2.5 rounded-[5px] ${s.tab === k ? 'bg-panel shadow-sm font-semibold' : 'text-muted'}`}><I size={14} />{l}</button>))}
      </div>
      {three && <>
        {views.map(([k, l]) => <button key={k} className="tool !px-1.5" aria-pressed={s.view.name === k} onClick={() => s.set({ view: { name: k, n: s.view.n + 1 } })}>{l}</button>)}
        <span className="w-px h-5 bg-line mx-1" />
        <button className="tool" title="Fit to window (F)" aria-label="Fit to window" onClick={() => s.set({ view: { name: s.view.name, n: s.view.n + 1 } })}><Maximize size={15} /></button>
        <button className="tool" title="Orthographic view" aria-label="Orthographic view" aria-pressed={s.ortho} onClick={() => s.set({ ortho: !s.ortho })}>Ortho</button>
        <button className="tool" title="Wireframe" aria-label="Wireframe" aria-pressed={s.wire} onClick={() => s.set({ wire: !s.wire })}>Wire</button>
        <button className="tool" title="Grid and axes" aria-label="Grid and axes" aria-pressed={s.grid} onClick={() => s.set({ grid: !s.grid })}><Grid3x3 size={15} /></button>
        <button className="tool" title="Dimensions" aria-label="Dimensions" aria-pressed={s.dims} onClick={() => s.set({ dims: !s.dims })}><MoveHorizontal size={16} /></button>
        <button className="tool" title="Measure between two points" aria-label="Measure" aria-pressed={s.measure} onClick={() => s.set({ measure: !s.measure })}><Ruler size={15} /></button>
        <button className="tool" title="Lay the picture over the model" aria-label="Picture overlay" aria-pressed={s.overlay > 0}
          onClick={() => s.set(s.overlay ? { overlay: 0, ortho: false, view: { name: 'iso', n: s.view.n + 1 } } : { overlay: 0.5, ortho: true, view: { name: 'front', n: s.view.n + 1 } })}><Layers2 size={15} /></button>
      </>}
      <div className="flex-1" />
      <button className="btn" disabled={!m || s.saved === 'saving'} onClick={save}>{s.saved === 'saving' ? 'Saving' : s.saved === 'saved' && m ? 'Saved' : 'Save'}</button>
      <div className="relative flex" ref={menu}>
        <button className={`btn rounded-r-none ${m ? 'btn-main' : ''}`} disabled={!m || !!s.job} onClick={() => exportAs('skp')}>Export SKP</button>
        <button className={`btn rounded-l-none -ml-px !px-1.5 ${m ? 'btn-main border-l-white/40' : ''}`} aria-label="More export formats" aria-expanded={open} disabled={!m || !!s.job} onClick={() => setOpen(!open)}><ChevronDown size={15} /></button>
        {open && (
          <div className="absolute right-0 top-9 z-50 w-64 bg-panel border border-line rounded-md shadow-lg p-1">
            {[['step', 'STEP', 'Exact solids for CAD'], ['dxf', 'DXF', 'Front view, 1:1, for CNC and drawings'], ['glb', 'GLB', '3D viewers and web'], ['obj', 'OBJ', 'Most 3D software (zip)'], ['stl', 'STL', 'All visible parts, one file'], ['p2s', 'P2S', 'For the SketchUp extension']].map(([k, l, d]) => (
              <button key={k} className="w-full flex gap-3 text-left px-2 py-1.5 rounded hover:bg-wash" onClick={() => { setOpen(false); exportAs(k) }}>
                <b className="w-9 font-semibold">{l}</b><span className="text-muted">{d}</span></button>))}
          </div>)}
      </div>
    </header>
  )
}
