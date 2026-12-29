import { useEffect, useMemo, useRef, useState } from 'react'
import { Canvas, useFrame, useThree, type ThreeEvent } from '@react-three/fiber'
import { Grid, Line, OrbitControls, OrthographicCamera, PerspectiveCamera } from '@react-three/drei'
import * as T from 'three'
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js'
import { toCreasedNormals } from 'three/addons/utils/BufferGeometryUtils.js'
import { useApp } from './store'
import { picture } from './engine'
import type { Comp, MeshData } from './types'

const BLUE = '#1f4fd8', K = 0.001      // the scene is in metres, the model in millimetres

export default function Viewport() {
  const s = useApp()
  return (
    <div className="absolute inset-0 bg-[linear-gradient(#f3f5f6,#d9dfe2)]">
      <Canvas dpr={[1, 2]} gl={{ antialias: true, preserveDrawingBuffer: true }} frameloop="demand" onPointerMissed={(e) => { if (e.type === 'click' && !s.measure) s.set({ selected: [] }) }}>
        <Scene />
      </Canvas>
      <div className="absolute left-3 bottom-3 text-muted pointer-events-none">{s.measure ? 'Click two points to measure. Points snap to corners.' : 'Drag to orbit, right-drag to pan, scroll to zoom'}</div>
      {s.overlay > 0 && <label className="absolute left-1/2 -translate-x-1/2 top-3 flex items-center gap-2 bg-panel border border-line rounded-md px-3 h-8">Picture
        <input type="range" min={0.1} max={1} step={0.05} value={s.overlay} className="accent-blue" onChange={(e) => s.set({ overlay: Number(e.target.value) })} />Overlay</label>}
      {s.busy && <div className="absolute right-3 top-3 text-muted" role="status">Updating</div>}
    </div>
  )
}

function Env() {
  const { gl, scene, invalidate } = useThree()
  useEffect(() => {
    const p = new T.PMREMGenerator(gl), t = p.fromScene(new RoomEnvironment(), 0.04).texture
    scene.environment = t; scene.environmentIntensity = 0.75; invalidate()
    return () => { t.dispose(); p.dispose(); scene.environment = null }
  }, [gl, scene])
  return null
}

function Scene() {
  const s = useApp()
  const comps = s.model!.components
  const box = useMemo(() => {
    const b = new T.Box3()
    for (const c of comps) {
      const m = s.meshes[c.id]
      if (!m?.v || !c.visible) continue
      const h = new T.Vector3(...m.size).multiplyScalar(0.5), p = new T.Vector3(...c.position)
      const q = new T.Box3(h.clone().negate(), h.clone()).applyMatrix4(new T.Matrix4().makeRotationFromEuler(new T.Euler(...c.rotation.map(T.MathUtils.degToRad) as [number, number, number])))
      b.union(q.translate(p))
    }
    return b.isEmpty() ? new T.Box3(new T.Vector3(-500, 0, -50), new T.Vector3(500, 1000, 50)) : b
  }, [comps, s.meshes])
  return <>
    <Env />
    <directionalLight position={[3, 6, 5]} intensity={1.4} /><directionalLight position={[-4, 3, -5]} intensity={0.6} />
    <Rig box={box} />
    {s.grid && <><Grid position={[0, box.min.y * K - 0.001, 0]} args={[30, 30]} cellSize={0.1} sectionSize={1} cellColor="#b9c3c8" sectionColor="#8f9ca3" cellThickness={0.5} sectionThickness={0.9} fadeDistance={22} infiniteGrid side={T.DoubleSide} />
      <axesHelper args={[0.4]} position={[box.min.x * K - 0.3, box.min.y * K, 0]} /></>}
    <group scale={K}>
      {comps.map((c) => c.visible && s.meshes[c.id]?.v && <Part key={c.id} c={c} m={s.meshes[c.id]} />)}
      {s.dims && <Dims box={box} />}
      {s.overlay > 0 && <Overlay z={box.max.z + 2} />}
    </group>
    {s.measure && <Measure />}
  </>
}

function Rig({ box }: { box: T.Box3 }) {
  const { view, ortho } = useApp()
  const { size, invalidate } = useThree()
  const controls = useThree((q) => q.controls) as any
  const cam = useRef<T.PerspectiveCamera & T.OrthographicCamera>(null!)
  useEffect(() => {
    const c = box.getCenter(new T.Vector3()).multiplyScalar(K), d = box.getSize(new T.Vector3()).multiplyScalar(K)
    const dir = { iso: [0.62, 0.28, 1], front: [0, 0, 1], back: [0, 0, -1], left: [-1, 0, 0], right: [1, 0, 0], top: [0, 1, 0.0001] }[view.name]
    const n = new T.Vector3(...dir).normalize()
    const w = view.name === 'left' || view.name === 'right' ? d.z : view.name === 'iso' ? d.x * 0.9 + d.z : d.x, h = view.name === 'top' ? d.z : d.y
    const asp = size.width / size.height, half = Math.max(h / 2, w / 2 / asp, 0.1) * 1.28
    const o = cam.current, r = half / Math.tan(T.MathUtils.degToRad(17.5)) + d.z / 2
    o.position.copy(c).addScaledVector(n, ortho ? 20 : r)
    o.up.set(0, 1, 0)
    if (ortho) { o.zoom = size.height / (2 * half) }
    o.lookAt(c); o.updateProjectionMatrix()
    if (controls) { controls.target.copy(c); controls.update() }
    invalidate()
  }, [view.n, ortho, size.width > 0, controls])
  return <>
    {ortho ? <OrthographicCamera ref={cam as any} makeDefault near={0.01} far={200} /> : <PerspectiveCamera ref={cam as any} makeDefault fov={35} near={0.02} far={200} />}
    <OrbitControls key={ortho ? 'o' : 'p'} makeDefault enableDamping={false} zoomToCursor />
  </>
}

function useGeo(m: MeshData) {
  const g = useMemo(() => {
    const a = new T.BufferGeometry()
    a.setAttribute('position', new T.Float32BufferAttribute(m.v, 3)); a.setIndex(m.t)
    const face = toCreasedNormals(a, 0.5)
    const pts: number[] = []
    for (const e of m.e) for (let i = 0; i + 5 < e.length; i += 3) pts.push(e[i], e[i + 1], e[i + 2], e[i + 3], e[i + 4], e[i + 5])
    const edge = new T.BufferGeometry()
    edge.setAttribute('position', new T.Float32BufferAttribute(pts, 3))
    return { face, edge }
  }, [m])
  useEffect(() => () => { g.face.dispose(); g.edge.dispose() }, [g])
  return g
}

function Part({ c, m }: { c: Comp; m: MeshData }) {
  const { selected, set, wire, measure } = useApp()
  const { face, edge } = useGeo(m)
  const [hot, setHot] = useState(false)
  const on = selected.includes(c.id), clear = c.material.opacity < 1
  const metal = c.material.type === 'metal'
  const { invalidate } = useThree()
  useEffect(() => { invalidate() })
  const pick = (e: ThreeEvent<MouseEvent>) => {
    if (measure || e.delta > 4) return
    e.stopPropagation()
    const add = e.nativeEvent.ctrlKey || e.nativeEvent.metaKey || e.nativeEvent.shiftKey
    set({ selected: add ? (on ? selected.filter((i) => i !== c.id) : [...selected, c.id]) : [c.id] })
  }
  return (
    <group position={c.position} rotation={c.rotation.map(T.MathUtils.degToRad) as [number, number, number]}>
      <mesh geometry={face} userData={{ part: true }} onClick={pick} onPointerOver={(e) => { e.stopPropagation(); setHot(true) }} onPointerOut={() => setHot(false)} renderOrder={clear ? 2 : 0}>
        <meshStandardMaterial key={`${clear}${wire}`} color={on ? '#6f93f2' : c.material.color} metalness={metal ? 0.55 : 0} roughness={metal ? 0.5 : clear ? 0.08 : 0.75}
          emissive={BLUE} emissiveIntensity={on ? 0.12 : hot ? 0.1 : 0} transparent={clear || wire} opacity={wire ? 0.03 : clear ? (on ? 0.6 : c.material.opacity) : 1} depthWrite={!clear && !wire}
          polygonOffset polygonOffsetFactor={1} polygonOffsetUnits={1} />
      </mesh>
      <lineSegments geometry={edge} raycast={() => null} renderOrder={3}>
        <lineBasicMaterial key={String(wire)} color={on ? BLUE : wire ? '#2c363c' : clear ? '#5d8a90' : '#0d1114'} transparent opacity={on || wire ? 1 : 0.55} /></lineSegments>
    </group>
  )
}

/** Screen label pinned to a 3D point. Plain DOM next to the canvas, so it stays sharp at any zoom. */
function Tag({ at, text, kind = '' }: { at: [number, number, number]; text: string; kind?: '' | 'blue' | 'dot' }) {
  const o = useRef<T.Group>(null), el = useRef<HTMLDivElement>(null)
  const { gl, invalidate } = useThree()
  useEffect(() => {
    const d = document.createElement('div')
    d.className = 'absolute left-0 top-0 pointer-events-none whitespace-pre text-center font-semibold text-[12px] ' +
      (kind === 'dot' ? 'w-2.5 h-2.5 rounded-full border-2 border-blue bg-white' : kind === 'blue' ? 'px-1.5 py-px rounded bg-blue text-white' : 'px-1.5 rounded bg-panel border border-line')
    gl.domElement.parentElement!.append(d); el.current = d; invalidate()
    return () => d.remove()
  }, [kind])
  useEffect(() => { el.current!.textContent = text; invalidate() })
  useFrame(({ camera, size }) => {
    const v = o.current!.getWorldPosition(new T.Vector3()).project(camera)
    el.current!.style.transform = `translate(${((v.x + 1) / 2) * size.width}px, ${((1 - v.y) / 2) * size.height}px) translate(-50%, -50%)`
    el.current!.style.visibility = Math.abs(v.z) > 1 ? 'hidden' : 'visible'
  })
  return <group ref={o} position={at} />
}

function Dims({ box }: { box: T.Box3 }) {
  const { selected, meshes, model, overlay } = useApp()
  const { min: a, max: b } = box, o = Math.max(b.x - a.x, b.y - a.y) * 0.06
  const c = selected.length === 1 ? model!.components.find((x) => x.id === selected[0] && x.visible) : undefined, m = c && meshes[c.id]
  const L = (p: number[][], k: string) => <Line key={k} points={p as [number, number, number][]} color="#4a5860" lineWidth={1} />
  const f = (v: number) => `${Math.round(v * 10) / 10}`
  if (overlay) return null
  const y = a.y + 1, z = b.z
  return <>
    {L([[a.x, b.y + o, z], [b.x, b.y + o, z]], 'w')}{L([[a.x, b.y + o * 0.2, z], [a.x, b.y + o * 1.25, z]], 'w1')}{L([[b.x, b.y + o * 0.2, z], [b.x, b.y + o * 1.25, z]], 'w2')}
    <Tag at={[(a.x + b.x) / 2, b.y + o, z]} text={`${f(b.x - a.x)} mm`} />
    {L([[a.x - o, y, z], [a.x - o, b.y, z]], 'h')}{L([[a.x - o * 0.2, y, z], [a.x - o * 1.25, y, z]], 'h1')}{L([[a.x - o * 0.2, b.y, z], [a.x - o * 1.25, b.y, z]], 'h2')}
    <Tag at={[a.x - o, (a.y + b.y) / 2, z]} text={`${f(b.y - a.y)} mm`} />
    {c && m && <Tag kind="blue" at={c.position} text={`${f(m.size[0])} × ${f(m.size[1])} × ${f(m.size[2])}`} />}
  </>
}

function Overlay({ z }: { z: number }) {
  const { id, analysis, model, overlay } = useApp()
  const { invalidate } = useThree()
  const [tex, setTex] = useState<T.Texture | null>(null)
  useEffect(() => {
    const t = new T.TextureLoader().load(picture(id!, 'work', analysis!.stamp), () => { t.colorSpace = T.SRGBColorSpace; setTex(t); setTimeout(invalidate) })
    return () => t.dispose()
  }, [id, analysis!.stamp])
  useEffect(() => { invalidate() })
  if (!tex) return null
  const [w, h] = analysis!.size, [sx, sy] = model!.mm_per_px, [ox, oy] = model!.origin_px
  return <mesh position={[(w / 2 - ox) * sx, (oy - h / 2) * sy, z]} raycast={() => null} renderOrder={9}><planeGeometry args={[w * sx, h * sy]} />
    <meshBasicMaterial map={tex} transparent opacity={overlay} depthWrite={false} toneMapped={false} /></mesh>
}

function Measure() {
  const { scene, camera, gl, raycaster, invalidate } = useThree()
  const [p, setP] = useState<T.Vector3[]>([])
  useEffect(() => {
    let down = [0, 0]
    const d = (e: PointerEvent) => { down = [e.clientX, e.clientY] }
    const up = (e: PointerEvent) => {
      if (Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 4 || e.button) return
      const r = gl.domElement.getBoundingClientRect()
      const at = new T.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, 1 - ((e.clientY - r.top) / r.height) * 2)
      raycaster.setFromCamera(at, camera)
      const parts: T.Object3D[] = []
      scene.traverse((o) => { if (o.userData.part) parts.push(o) })
      const hit = raycaster.intersectObjects(parts, false)[0]
      if (!hit) return
      const pos = (hit.object as T.Mesh).geometry.getAttribute('position'), v = new T.Vector3()
      let best = hit.point.clone(), bd = 14                                    // snap within 14 screen pixels
      for (let i = 0; i < pos.count; i++) {
        v.fromBufferAttribute(pos, i).applyMatrix4(hit.object.matrixWorld)
        const q = v.clone().project(camera), dd = Math.hypot((q.x - at.x) * r.width / 2, (q.y - at.y) * r.height / 2)
        if (dd < bd && v.distanceTo(hit.point) < 0.25) { bd = dd; best = v.clone() }
      }
      setP((o) => (o.length > 1 ? [best] : [...o, best])); setTimeout(invalidate)
    }
    const el = gl.domElement
    el.addEventListener('pointerdown', d); el.addEventListener('pointerup', up)
    return () => { el.removeEventListener('pointerdown', d); el.removeEventListener('pointerup', up) }
  }, [camera])
  const f = (v: number) => (v / K).toFixed(1)
  return <>
    {p.map((q, i) => <Tag key={i} kind="dot" at={q.toArray()} text="" />)}
    {p.length === 2 && <><Line points={p} color={BLUE} lineWidth={2} depthTest={false} />
      <Tag kind="blue" at={p[0].clone().lerp(p[1], 0.5).toArray()} text={`${f(p[0].distanceTo(p[1]))} mm\nacross ${f(Math.abs(p[0].x - p[1].x))}, up ${f(Math.abs(p[0].y - p[1].y))}, deep ${f(Math.abs(p[0].z - p[1].z))}`} /></>}
  </>
}
