export type P2 = [number, number]
export type Prim = { t: 'L' | 'A' | 'S'; p: P2[] } | { t: 'C'; c: P2; r: number }
export type Path = Prim[]
export interface Hole { id: string; kind: 'circle' | 'shape'; path: Path }
export interface Material { type: string; name: string; color: string; opacity: number }
export interface Comp {
  id: string; name: string; category: string; group: string; type: 'member' | 'sheet'
  path?: Path; section?: { type: 'box' | 'round' | 'flat'; width: number; depth: number; wall: number }
  outline?: Path; holes?: Hole[]; thickness?: number; mitres: unknown[]; joins: string[]
  position: [number, number, number]; rotation: [number, number, number]
  material: Material; visible: boolean; estimated: Record<string, string>; confidence: number; region?: string; depth_hint?: number | null
}
export interface Model {
  version: number; width: number; height: number; estimated: Record<string, string>; mm_per_px: P2; origin_px: P2
  components: Comp[]; notes: string[]; dimensions?: { width: number | null; height: number | null }
}
export interface MeshData { v: number[]; t: number[]; e: number[][]; size: [number, number, number]; volume: number; error?: string }
export interface Region {
  id: string; kind: 'structure' | 'cell'; cls: string; confidence: number; reason: string; parent: string | null; outline: P2[]; manual: boolean
}
export interface Analysis {
  size: P2; bounds: [number, number, number, number]; method: string; confidence: number; straightened: boolean; warnings: string[]
  quad: P2[] | null; original_size: P2; regions: Region[]; ai: Record<string, unknown>; stamp: number
}
export interface Report {
  issues: { ids: string[]; level: string; message: string }[]; solids: number; watertight: number
  match?: { iou: number; mean_mm: number; p95_mm: number; max_mm: number; px_mm: number }
}
export interface Job { state: string; stage: string; progress: number; error: string | null; result: any }
export interface Settings { quad: P2[] | null; straighten: string; full_image: boolean; classes: Record<string, string>; manual: { points: P2[]; cls: string }[] }
export const CLASS: Record<string, { label: string; color: string }> = {
  auto: { label: 'Frame or panel (automatic)', color: '#1f4fd8' }, frame: { label: 'Metal frame', color: '#1f4fd8' },
  cnc: { label: 'CNC cut panel', color: '#b4562a' }, glass: { label: 'Glass', color: '#0f93a8' },
  fluted_glass: { label: 'Fluted glass', color: '#12806b' }, metal_panel: { label: 'Metal sheet', color: '#6b5ea8' },
  wood_panel: { label: 'Wood panel', color: '#8a5a1e' }, stone_panel: { label: 'Stone / marble panel', color: '#6b7f8f' }, open: { label: 'Open (no material)', color: '#ffffff' },
  ignore: { label: 'Leave out', color: '#888888' },
}
