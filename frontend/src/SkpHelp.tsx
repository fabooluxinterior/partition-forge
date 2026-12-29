import { useEffect, useRef } from 'react'
import { WEB, extensionUrl } from './engine'
import { exportAs, get_, useApp } from './store'
export default function SkpHelp() {
  const { skpHelp, set, system } = useApp()
  const d = useRef<HTMLDialogElement>(null)
  useEffect(() => { d.current?.showModal() }, [])
  const close = () => set({ skpHelp: null })
  return (
    <dialog ref={d} onClose={close} className="m-auto w-[520px] rounded-lg border border-line bg-panel p-5 backdrop:bg-ink/40">
      <h2 className="text-[16px] font-semibold">Save as .skp with SketchUp</h2>
      <p className="mt-1.5 text-muted">{skpHelp || (WEB ? 'Only SketchUp itself can write a real .skp file, so SketchUp on your computer finishes the job:' : 'Only SketchUp can write a real .skp file, and it was not found on this computer. Any computer with SketchUp Pro or Make for desktop can do it:')}</p>
      {skpHelp && <p className="mt-1.5 text-muted">You can also finish it by hand:</p>}
      <ol className="mt-3 space-y-3 list-decimal pl-5">
        <li>Download the extension once and install it in SketchUp: Extensions, Extension Manager, Install Extension.
          <div className="mt-1.5"><button className="btn" onClick={() => get_(extensionUrl, 'partition_forge.rbz')}>Download extension (.rbz)</button></div></li>
        <li>Download this model.
          <div className="mt-1.5"><button className="btn" onClick={() => { close(); exportAs('p2s') }}>Download model (.p2s)</button></div></li>
        <li>In SketchUp choose Extensions, Import Partition Forge Model, then File, Save.</li>
      </ol>
      <p className="mt-3 text-muted">Every part arrives as its own named group with its size, place and material.</p>
      <div className="mt-4 flex justify-end gap-2">
        {system?.sketchup && <button className="btn" onClick={() => { close(); exportAs('skp') }}>Try automatic again</button>}
        <button className="btn btn-main" onClick={close}>Close</button></div>
    </dialog>
  )
}
