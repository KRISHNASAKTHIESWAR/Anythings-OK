import { forceCollide, forceLink, forceManyBody, forceSimulation, forceX, forceY, type SimulationNodeDatum } from 'd3-force'
import { lazy, Suspense, useEffect, useMemo, useRef, useState } from 'react'
import type { GraphData } from '../api'
// three.js is large: load it only when the 3D view is first shown.
const Graph3D = lazy(() => import('./Graph3D').then((m) => ({ default: m.Graph3D })))

const TYPES = ['PERSON', 'ORGANIZATION', 'LOCATION', 'CONCEPT', 'EVENT', 'TECHNOLOGY', 'DOCUMENT', 'OTHER'] as const
type EntityType = (typeof TYPES)[number]

const typeOf = (t: string | null): EntityType => (TYPES as readonly string[]).includes(t ?? '') ? (t as EntityType) : 'OTHER'
const colorOf = (t: EntityType) => `var(--t-${t.toLowerCase()})`
const label = (t: string) => t.charAt(0) + t.slice(1).toLowerCase()

interface Node extends SimulationNodeDatum {
  id: string
  type: EntityType
  degree: number
  x: number
  y: number
}

interface Edge {
  source: Node
  target: Node
  relation: string
}

/** Run the force layout to rest once; the view is static afterwards (fast, no jitter). */
function layout(data: GraphData): { nodes: Node[]; edges: Edge[] } {
  const byId = new Map<string, Node>()
  for (const e of data.entities) byId.set(e.name, { id: e.name, type: typeOf(e.type), degree: 0, x: 0, y: 0 })
  const links = data.relationships
    .filter((r) => byId.has(r.source) && byId.has(r.target))
    .map((r) => ({ source: r.source, target: r.target, relation: r.relation ?? 'RELATED_TO' }))
  for (const l of links) {
    byId.get(l.source)!.degree++
    byId.get(l.target)!.degree++
  }
  const nodes = [...byId.values()]
  const sim = forceSimulation(nodes)
    .force('link', forceLink<Node, { source: string | Node; target: string | Node }>(links).id((d) => d.id).distance(60))
    .force('charge', forceManyBody().strength(-120).distanceMax(300))
    // Pull every cluster toward the middle so disconnected components don't drift apart.
    .force('x', forceX(0).strength(0.08))
    .force('y', forceY(0).strength(0.08))
    .force('collide', forceCollide<Node>().radius((d) => radius(d) + 4))
    .stop()
  sim.tick(Math.min(400, 120 + nodes.length))
  return { nodes, edges: links as unknown as Edge[] }
}

const radius = (n: Node) => 5 + Math.min(10, Math.sqrt(n.degree) * 2.4)

export function GraphView({
  data,
  loading,
  error,
  initialSelected,
}: {
  data: GraphData | null
  loading: boolean
  error: string | null
  initialSelected?: string | null
}) {
  const [mode, setMode] = useState<'2d' | '3d'>(() => (localStorage.getItem('graph-mode') === '2d' ? '2d' : '3d'))
  const [rotate, setRotate] = useState(true)
  const chooseMode = (m: '2d' | '3d') => {
    setMode(m)
    localStorage.setItem('graph-mode', m)
  }
  const { nodes, edges } = useMemo(() => (data ? layout(data) : { nodes: [], edges: [] }), [data])
  const [view, setView] = useState({ x: 0, y: 0, k: 1 })
  const [selected, setSelected] = useState<string | null>(null)
  const [query, setQuery] = useState('')
  const [hidden, setHidden] = useState<Set<EntityType>>(new Set())
  const svgRef = useRef<SVGSVGElement>(null)
  const nodes3d = useMemo(() => nodes.map((n) => ({ id: n.id, type: n.type, degree: n.degree })), [nodes])
  const edges3d = useMemo(() => edges.map((e) => ({ source: e.source.id, target: e.target.id, relation: e.relation })), [edges])
  const drag = useRef<{ x: number; y: number; moved: boolean } | null>(null)

  const presentTypes = useMemo(() => TYPES.filter((t) => nodes.some((n) => n.type === t)), [nodes])

  // Fit the whole graph in view whenever the data changes.
  useEffect(() => {
    const svg = svgRef.current
    if (!svg || nodes.length === 0) return
    const { width, height } = svg.getBoundingClientRect()
    if (width === 0) return // hidden while the 3D view is showing; fit again when 2D returns
    const xs = nodes.map((n) => n.x)
    const ys = nodes.map((n) => n.y)
    const w = Math.max(...xs) - Math.min(...xs) + 120
    const h = Math.max(...ys) - Math.min(...ys) + 120
    const k = Math.min(2, Math.max(0.2, Math.min(width / w, height / h)))
    const cx = (Math.max(...xs) + Math.min(...xs)) / 2
    const cy = (Math.max(...ys) + Math.min(...ys)) / 2
    setView({ x: width / 2 - cx * k, y: height / 2 - cy * k, k })
  }, [nodes, mode])

  // New data clears the selection, except when we arrived here from the Insights tab.
  const [seenNodes, setSeenNodes] = useState(nodes)
  if (seenNodes !== nodes) {
    setSeenNodes(nodes)
    setSelected(initialSelected && nodes.some((n) => n.id === initialSelected) ? initialSelected : null)
  }

  // Wheel zoom around the pointer (non-passive so the page doesn't scroll).
  useEffect(() => {
    const svg = svgRef.current
    if (!svg) return
    const onWheel = (e: WheelEvent) => {
      e.preventDefault()
      const rect = svg.getBoundingClientRect()
      const px = e.clientX - rect.left
      const py = e.clientY - rect.top
      setView((v) => {
        const k = Math.min(4, Math.max(0.15, v.k * Math.exp(-e.deltaY * 0.0015)))
        return { k, x: px - ((px - v.x) * k) / v.k, y: py - ((py - v.y) * k) / v.k }
      })
    }
    svg.addEventListener('wheel', onWheel, { passive: false })
    return () => svg.removeEventListener('wheel', onWheel)
  }, [])

  const visible = (n: Node) => !hidden.has(n.type)
  const q = query.trim().toLowerCase()
  const matches = useMemo(() => new Set(q ? nodes.filter((n) => n.id.includes(q)).map((n) => n.id) : []), [nodes, q])
  const neighbors = useMemo(() => {
    if (!selected) return null
    const set = new Set([selected])
    for (const e of edges) {
      if (e.source.id === selected) set.add(e.target.id)
      if (e.target.id === selected) set.add(e.source.id)
    }
    return set
  }, [edges, selected])
  const focus = neighbors ?? (matches.size ? matches : null)
  const topLabels = useMemo(
    () => new Set([...nodes].sort((a, b) => b.degree - a.degree).slice(0, 15).map((n) => n.id)),
    [nodes],
  )
  const showLabel = (n: Node) => view.k > 1.4 || topLabels.has(n.id) || focus?.has(n.id)
  const selectedNode = nodes.find((n) => n.id === selected)
  const selectedEdges = edges.filter((e) => e.source.id === selected || e.target.id === selected)

  function centerOn(id: string) {
    const n = nodes.find((x) => x.id === id)
    const svg = svgRef.current
    if (!n || !svg) return
    const { width, height } = svg.getBoundingClientRect()
    setView((v) => ({ ...v, x: width / 2 - n.x * v.k, y: height / 2 - n.y * v.k }))
    setSelected(id)
  }

  return (
    <>
      <div className="graph-toolbar">
        <input
          type="search"
          placeholder="Find an entity…"
          aria-label="Find an entity"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && matches.size) centerOn([...matches][0])
          }}
        />
        <div className="seg" role="group" aria-label="View mode">
          {(['3d', '2d'] as const).map((m) => (
            <button key={m} aria-pressed={mode === m} onClick={() => chooseMode(m)}>
              {m.toUpperCase()}
            </button>
          ))}
        </div>
        {mode === '3d' && (
          <button className="seg-btn" aria-pressed={rotate} onClick={() => setRotate((r) => !r)} title="Slowly orbit the camera">
            ⟳ Orbit
          </button>
        )}
        <div className="legend" role="group" aria-label="Entity types (click to show or hide)">
          {presentTypes.map((t) => (
            <button
              key={t}
              aria-pressed={!hidden.has(t)}
              onClick={() =>
                setHidden((prev) => {
                  const next = new Set(prev)
                  if (next.has(t)) next.delete(t)
                  else next.add(t)
                  return next
                })
              }
            >
              <span className="swatch" style={{ background: colorOf(t) }} />
              {label(t)} ({nodes.filter((n) => n.type === t).length})
            </button>
          ))}
        </div>
      </div>

      <div className={`graph-wrap${mode === '3d' ? ' is3d' : ''}`}>
        {mode === '3d' && nodes.length > 0 && (
          <Suspense fallback={<div className="graph-empty">Loading 3D view…</div>}>
            <Graph3D
              nodes={nodes3d}
              edges={edges3d}
              hidden={hidden}
              selected={selected}
              matches={matches}
              autoRotate={rotate}
              onSelect={setSelected}
            />
          </Suspense>
        )}
        <svg style={mode === '3d' ? { display: 'none' } : undefined}
          ref={svgRef}
          role="img"
          aria-label={`Knowledge graph with ${nodes.length} entities and ${edges.length} relationships`}
          onPointerDown={(e) => {
            drag.current = { x: e.clientX, y: e.clientY, moved: false }
            ;(e.target as Element).setPointerCapture?.(e.pointerId)
          }}
          onPointerMove={(e) => {
            const d = drag.current
            if (!d) return
            const dx = e.clientX - d.x
            const dy = e.clientY - d.y
            if (Math.abs(dx) + Math.abs(dy) > 2) d.moved = true
            d.x = e.clientX
            d.y = e.clientY
            setView((v) => ({ ...v, x: v.x + dx, y: v.y + dy }))
          }}
          onPointerUp={(e) => {
            const d = drag.current
            drag.current = null
            if (d && !d.moved) {
              const id = (e.target as Element).getAttribute('data-id')
              setSelected(id)
            }
          }}
        >
          <g transform={`translate(${view.x},${view.y}) scale(${view.k})`}>
            {edges.map((e, i) =>
              visible(e.source) && visible(e.target) ? (
                <line
                  key={i}
                  x1={e.source.x}
                  y1={e.source.y}
                  x2={e.target.x}
                  y2={e.target.y}
                  className={
                    selected && (e.source.id === selected || e.target.id === selected)
                      ? 'hl'
                      : focus && !(focus.has(e.source.id) && focus.has(e.target.id))
                        ? 'dim'
                        : ''
                  }
                />
              ) : null,
            )}
            {nodes.filter(visible).map((n) => (
              <g key={n.id} className={focus && !focus.has(n.id) ? 'dim' : ''}>
                <circle
                  data-id={n.id}
                  cx={n.x}
                  cy={n.y}
                  r={radius(n)}
                  style={{ fill: colorOf(n.type) }}
                  className={n.id === selected ? 'sel' : ''}
                >
                  <title>{`${n.id} (${label(n.type)})`}</title>
                </circle>
                {showLabel(n) && (
                  <text x={n.x + radius(n) + 3} y={n.y + 4}>
                    {n.id}
                  </text>
                )}
              </g>
            ))}
          </g>
        </svg>

        {(loading || error || nodes.length === 0) && (
          <div className="graph-empty">
            {loading ? 'Loading graph…' : error ? `Could not load the graph: ${error}` : 'The graph is empty. Add a document to see its entities here.'}
          </div>
        )}

        {selectedNode && (
          <div className="node-card">
            <button className="icon-btn card-close" onClick={() => setSelected(null)} aria-label="Close">
              ✕
            </button>
            <h3>{selectedNode.id}</h3>
            <span className="legend">
              <span>
                <span className="swatch" style={{ background: colorOf(selectedNode.type) }} /> {label(selectedNode.type)} ·{' '}
                {selectedNode.degree} connection{selectedNode.degree === 1 ? '' : 's'}
              </span>
            </span>
            <ul>
              {selectedEdges.map((e, i) => {
                const outgoing = e.source.id === selectedNode.id
                const other = outgoing ? e.target : e.source
                return (
                  <li key={i}>
                    <span className="rel">
                      {outgoing ? '' : '← '}
                      {e.relation.replaceAll('_', ' ').toLowerCase()}
                      {outgoing ? ' →' : ''}
                    </span>
                    <button onClick={() => centerOn(other.id)}>{other.id}</button>
                  </li>
                )
              })}
            </ul>
          </div>
        )}

        {nodes.length > 0 && (
          <div className="hint">
            {mode === '3d'
              ? 'Drag to orbit · scroll to zoom · right-drag to pan · click a node to fly to it'
              : 'Scroll to zoom · drag to pan · click a node for its connections'}
          </div>
        )}
      </div>
    </>
  )
}
