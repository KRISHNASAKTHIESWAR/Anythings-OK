import { useMemo } from 'react'
import type { GraphData, Stats } from '../api'
import { CountUp } from './CountUp'

const TYPES = ['PERSON', 'ORGANIZATION', 'LOCATION', 'CONCEPT', 'EVENT', 'TECHNOLOGY', 'DOCUMENT', 'OTHER']
const typeOf = (t: string | null) => (t && TYPES.includes(t) ? t : 'OTHER')
const color = (t: string) => `var(--t-${t.toLowerCase()})`
const nice = (t: string) => t.charAt(0) + t.slice(1).toLowerCase()

interface Props {
  stats: Stats | null
  graph: GraphData | null
  error: string | null
  onOpenEntity: (name: string) => void
}

/** Dashboard over the graph: headline numbers, entity mix, hubs and relation types. */
export function Insights({ stats, graph, error, onOpenEntity }: Props) {
  const d = useMemo(() => {
    if (!graph) return null
    const degree = new Map<string, number>()
    const typeByName = new Map<string, string>()
    for (const e of graph.entities) {
      degree.set(e.name, 0)
      typeByName.set(e.name, typeOf(e.type))
    }
    const relCount = new Map<string, number>()
    for (const r of graph.relationships) {
      if (!degree.has(r.source) || !degree.has(r.target)) continue
      degree.set(r.source, degree.get(r.source)! + 1)
      degree.set(r.target, degree.get(r.target)! + 1)
      const k = (r.relation ?? 'RELATED_TO').replaceAll('_', ' ').toLowerCase()
      relCount.set(k, (relCount.get(k) ?? 0) + 1)
    }
    const byType = TYPES.map((t) => ({ t, n: [...typeByName.values()].filter((x) => x === t).length })).filter((x) => x.n > 0)
    const hubs = [...degree.entries()].sort((a, b) => b[1] - a[1]).slice(0, 10)
    const rels = [...relCount.entries()].sort((a, b) => b[1] - a[1]).slice(0, 8)
    const n = graph.entities.length
    const links = [...degree.values()].reduce((a, b) => a + b, 0) / 2
    return {
      byType,
      hubs: hubs.map(([name, deg]) => ({ name, deg, type: typeByName.get(name)! })),
      rels,
      avg: n ? (2 * links) / n : 0,
      isolated: [...degree.values()].filter((v) => v === 0).length,
      total: n,
    }
  }, [graph])

  const tiles = [
    { label: 'Entities', value: stats?.entities, hue: 'var(--t-person)' },
    { label: 'Relationships', value: stats?.relationships, hue: 'var(--t-location)' },
    { label: 'Communities', value: stats?.communities, hue: 'var(--t-document)' },
    { label: 'Text chunks', value: stats?.chunks, hue: 'var(--t-concept)' },
  ]
  const embedded = stats?.embedded_chunks
  const maxHub = d?.hubs[0]?.deg || 1
  const maxRel = d?.rels[0]?.[1] || 1

  return (
    <div className="insights">
      <section className="hero" aria-label="Headline numbers">
        {tiles.map((t) => (
          <div className="hero-tile" key={t.label} style={{ ['--hue' as string]: t.hue }}>
            <b>
              <CountUp value={t.value} />
            </b>
            <span>{t.label}</span>
          </div>
        ))}
      </section>

      {error && <p className="insight-note">Could not load graph details: {error}</p>}

      <div className="insight-grid">
        <section className="card" aria-label="Entity types">
          <h3>What the graph is made of</h3>
          {d ? (
            <>
              <div className="stackbar" role="img" aria-label="Share of each entity type">
                {d.byType.map((x) => (
                  <span key={x.t} style={{ flex: x.n, background: color(x.t) }} title={`${nice(x.t)}: ${x.n}`} />
                ))}
              </div>
              <ul className="mix">
                {d.byType.map((x) => (
                  <li key={x.t}>
                    <span className="swatch" style={{ background: color(x.t) }} />
                    {nice(x.t)}
                    <b>{x.n}</b>
                    <i>{Math.round((x.n / d.total) * 100)}%</i>
                  </li>
                ))}
              </ul>
            </>
          ) : (
            <p className="insight-note">Loading…</p>
          )}
        </section>

        <section className="card" aria-label="Shape of the graph">
          <h3>Shape</h3>
          {d ? (
            <div className="facts">
              <div>
                <b>{d.avg.toFixed(1)}</b>
                <span>connections per entity</span>
              </div>
              <div>
                <b>{d.isolated}</b>
                <span>entities with no links</span>
              </div>
              {embedded != null && stats && (
                <div>
                  <b>{stats.chunks ? Math.round((embedded / stats.chunks) * 100) : 0}%</b>
                  <span>chunks with semantic vectors</span>
                </div>
              )}
            </div>
          ) : (
            <p className="insight-note">Loading…</p>
          )}
        </section>

        <section className="card hubs" aria-label="Most connected entities">
          <h3>Most connected entities</h3>
          {d && d.hubs.length > 0 ? (
            <ol className="bars">
              {d.hubs.map((h) => (
                <li key={h.name}>
                  <button onClick={() => onOpenEntity(h.name)} title="Open in the graph">
                    <span className="bar-name">{h.name}</span>
                    <span className="bar-track">
                      <span className="bar-fill" style={{ width: `${(h.deg / maxHub) * 100}%`, background: color(h.type) }} />
                    </span>
                    <span className="bar-val">{h.deg}</span>
                  </button>
                </li>
              ))}
            </ol>
          ) : (
            <p className="insight-note">{d ? 'No entities yet. Add a document to get started.' : 'Loading…'}</p>
          )}
        </section>

        <section className="card rels" aria-label="Relationship types">
          <h3>Common relationships</h3>
          {d && d.rels.length > 0 ? (
            <ol className="bars">
              {d.rels.map(([name, n]) => (
                <li key={name}>
                  <div className="row">
                    <span className="bar-name">{name}</span>
                    <span className="bar-track">
                      <span className="bar-fill" style={{ width: `${(n / maxRel) * 100}%`, background: 'var(--accent)' }} />
                    </span>
                    <span className="bar-val">{n}</span>
                  </div>
                </li>
              ))}
            </ol>
          ) : (
            <p className="insight-note">{d ? 'No relationships yet.' : 'Loading…'}</p>
          )}
        </section>
      </div>
    </div>
  )
}
