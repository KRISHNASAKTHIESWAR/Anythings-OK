import ForceGraph3D, { type ForceGraph3DInstance } from '3d-force-graph'
import { useEffect, useMemo, useRef } from 'react'
import * as THREE from 'three'
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js'
import SpriteText from 'three-spritetext'

export interface Node3D {
  id: string
  type: string
  degree: number
}
export interface Edge3D {
  source: string
  target: string
  relation: string
}

interface Props {
  nodes: Node3D[]
  edges: Edge3D[]
  hidden: Set<string>
  selected: string | null
  matches: Set<string>
  autoRotate: boolean
  onSelect: (id: string | null) => void
}

type GNode = Node3D & { x?: number; y?: number; z?: number }
type GLink = { source: string | GNode; target: string | GNode; relation: string }

const typeColor = (type: string) => {
  const v = getComputedStyle(document.documentElement).getPropertyValue(`--t-${type.toLowerCase()}`).trim()
  return v || '#9a9a9a'
}
const nodeSize = (n: Node3D) => 2.2 + Math.min(7, Math.sqrt(n.degree) * 1.7)
const endId = (e: string | GNode) => (typeof e === 'string' ? e : e.id)

let glowTexture: THREE.Texture | null = null
function glow(): THREE.Texture {
  if (glowTexture) return glowTexture
  const c = document.createElement('canvas')
  c.width = c.height = 128
  const ctx = c.getContext('2d')!
  const g = ctx.createRadialGradient(64, 64, 0, 64, 64, 64)
  g.addColorStop(0, 'rgba(255,255,255,0.9)')
  g.addColorStop(0.3, 'rgba(255,255,255,0.28)')
  g.addColorStop(1, 'rgba(255,255,255,0)')
  ctx.fillStyle = g
  ctx.fillRect(0, 0, 128, 128)
  glowTexture = new THREE.CanvasTexture(c)
  return glowTexture
}

/** Immersive 3D view: glowing nodes with bloom, orbit camera, fly-to on select. */
export function Graph3D({ nodes, edges, hidden, selected, matches, autoRotate, onSelect }: Props) {
  const host = useRef<HTMLDivElement>(null)
  const fg = useRef<ForceGraph3DInstance | null>(null)
  const positions = useRef(new Map<string, GNode>())
  const live = useRef({ selected, matches, hidden, onSelect })
  useEffect(() => {
    live.current = { selected, matches, hidden, onSelect }
  })

  // Neighbours of the selected node (or the search matches) stay bright; the rest recede.
  const focus = useMemo(() => {
    if (selected) {
      const set = new Set([selected])
      for (const e of edges) {
        if (e.source === selected) set.add(e.target)
        if (e.target === selected) set.add(e.source)
      }
      return set
    }
    return matches.size ? matches : null
  }, [edges, selected, matches])

  const topLabels = useMemo(() => new Set([...nodes].sort((a, b) => b.degree - a.degree).slice(0, 14).map((n) => n.id)), [nodes])

  // Create the scene once.
  useEffect(() => {
    const el = host.current!
    const g = new ForceGraph3D(el, { controlType: 'orbit' })
      .backgroundColor('#04060d')
      .showNavInfo(false)
      .nodeRelSize(1)
      .linkOpacity(0.35)
      .linkWidth(0.4)
      .linkDirectionalParticleWidth(1.6)
      .linkDirectionalParticleSpeed(0.012)
      .onNodeClick((n) => live.current.onSelect((n as GNode).id))
      .onEngineStop(() => g.zoomToFit(900, 60))
      .onBackgroundClick(() => live.current.onSelect(null))
      .nodeLabel((n) => `<div class="tip3d">${(n as GNode).id}<span>${(n as GNode).type.toLowerCase()} · ${(n as GNode).degree} links</span></div>`)

    const bloom = new UnrealBloomPass(new THREE.Vector2(el.clientWidth, el.clientHeight), 0.9, 0.6, 0.15)
    g.postProcessingComposer().addPass(bloom)

    const controls = g.controls() as unknown as { autoRotate: boolean; autoRotateSpeed: number }
    controls.autoRotate = true
    controls.autoRotateSpeed = 0.6

    g.width(el.clientWidth).height(el.clientHeight)
    const ro = new ResizeObserver(() => g.width(el.clientWidth).height(el.clientHeight))
    ro.observe(el)
    fg.current = g
    return () => {
      ro.disconnect()
      g._destructor()
      fg.current = null
    }
  }, [])

  // Data and filters. Rebuilds the layout, so keep it off the selection path.
  useEffect(() => {
    const g = fg.current
    if (!g) return
    const kept = nodes.filter((n) => !hidden.has(n.type)).map((n) => ({ ...positions.current.get(n.id), ...n }))
    kept.forEach((n) => positions.current.set(n.id, n))
    const ids = new Set(kept.map((n) => n.id))
    const links = edges.filter((e) => ids.has(e.source) && ids.has(e.target)).map((e) => ({ ...e }))
    g.graphData({ nodes: kept, links })
    g.d3Force('charge')?.strength(-45)
    g.cooldownTicks(160)
  }, [nodes, edges, hidden])

  // Look: depends on the focus set. Re-applying accessors re-renders nodes and links in place.
  useEffect(() => {
    const g = fg.current
    if (!g) return
    g.nodeThreeObject((n) => {
      const node = n as GNode
      const dim = focus != null && !focus.has(node.id)
      const color = new THREE.Color(typeColor(node.type))
      const group = new THREE.Group()
      const size = nodeSize(node)
      const sphere = new THREE.Mesh(
        new THREE.SphereGeometry(size, 20, 20),
        new THREE.MeshBasicMaterial({ color, transparent: true, opacity: dim ? 0.12 : 1 }),
      )
      const halo = new THREE.Sprite(
        new THREE.SpriteMaterial({ map: glow(), color, transparent: true, opacity: dim ? 0.05 : 0.85, blending: THREE.AdditiveBlending, depthWrite: false }),
      )
      halo.scale.set(size * 5, size * 5, 1)
      group.add(sphere, halo)
      if (!dim && (topLabels.has(node.id) || focus?.has(node.id))) {
        const label = new SpriteText(node.id, 3.6, 'rgba(235,240,255,0.92)')
        label.fontFace = '-apple-system, Inter, sans-serif'
        label.position.y = size + 5
        label.material.depthWrite = false
        group.add(label)
      }
      return group
    })
    g.nodeThreeObjectExtend(false)
    const touches = (l: GLink) => selected != null && (endId(l.source) === selected || endId(l.target) === selected)
    g.linkColor((l) => {
      const link = l as GLink
      if (touches(link)) return '#8ec5ff'
      if (focus && !(focus.has(endId(link.source)) && focus.has(endId(link.target)))) return 'rgba(120,140,180,0.05)'
      return 'rgba(130,160,220,0.5)'
    })
    g.linkWidth((l) => (touches(l as GLink) ? 1.2 : 0.4))
    g.linkDirectionalParticles((l) => (touches(l as GLink) ? 3 : 0))
  }, [focus, selected, topLabels, nodes, hidden])

  // Fly to the selected node.
  useEffect(() => {
    const g = fg.current
    if (!g || !selected) return
    const n = positions.current.get(selected)
    if (n?.x == null) return
    const dist = 90
    const r = 1 + dist / (Math.hypot(n.x, n.y ?? 0, n.z ?? 0) || 1)
    g.cameraPosition({ x: n.x * r, y: (n.y ?? 0) * r, z: (n.z ?? 0) * r }, { x: n.x, y: n.y ?? 0, z: n.z ?? 0 }, 900)
  }, [selected])

  // Orbit drifts only when asked and nothing is selected.
  useEffect(() => {
    const controls = fg.current?.controls() as unknown as { autoRotate: boolean } | undefined
    if (controls) controls.autoRotate = autoRotate && !selected
  }, [autoRotate, selected])

  return <div ref={host} className="graph3d" />
}
