import { useCallback, useEffect, useState } from 'react'
import { api, type DocumentInfo, type GraphData, type Health, type Stats } from './api'
import { Chat } from './components/Chat'
import { GraphView } from './components/GraphView'
import { Insights } from './components/Insights'
import { Sidebar } from './components/Sidebar'

type Tab = 'chat' | 'insights' | 'graph'
const HEALTH_RETRY_MS = 5000

export default function App() {
  const [tab, setTabState] = useState<Tab>(() => (location.hash === '#graph' ? 'graph' : location.hash === '#insights' ? 'insights' : 'chat'))
  const setTab = (t: Tab) => {
    setTabState(t)
    history.replaceState(null, '', t === 'chat' ? location.pathname : `#${t}`)
  }
  const [health, setHealth] = useState<Health | null>(null)
  const [healthError, setHealthError] = useState<string | null>(null)
  const [stats, setStats] = useState<Stats | null>(null)
  const [documents, setDocuments] = useState<DocumentInfo[]>([])
  const [graph, setGraph] = useState<GraphData | null>(null)
  const [graphError, setGraphError] = useState<string | null>(null)
  const [focusEntity, setFocusEntity] = useState<string | null>(null)
  const [version, setVersion] = useState(0) // bumped whenever the graph changes

  // Health: retry until the API answers, so starting the frontend first is fine.
  useEffect(() => {
    let timer: ReturnType<typeof setTimeout>
    const check = () =>
      api
        .health()
        .then((h) => {
          setHealth(h)
          setHealthError(null)
        })
        .catch((e: Error) => {
          setHealth(null)
          setHealthError(e.message)
          timer = setTimeout(check, HEALTH_RETRY_MS)
        })
    check()
    return () => clearTimeout(timer)
  }, [])

  // Stats + documents whenever the API comes up or the graph changes.
  useEffect(() => {
    if (!health?.neo4j) return
    api.stats().then(setStats).catch(() => setStats(null))
    api.documents().then(setDocuments).catch(() => setDocuments([]))
  }, [health, version])

  // Graph data when the Graph or Insights tab is open.
  useEffect(() => {
    if (tab === 'chat' || !health?.neo4j) return
    api
      .graph()
      .then((g) => {
        setGraph(g)
        setGraphError(null)
      })
      .catch((e: Error) => setGraphError(e.message))
  }, [tab, health, version])

  const onGraphChanged = useCallback(() => setVersion((v) => v + 1), [])

  return (
    <div className="app">
      <Sidebar
        health={health}
        healthError={healthError}
        stats={stats}
        documents={documents}
        onGraphChanged={onGraphChanged}
      />
      <main className="main">
        <div className="tabs" role="tablist">
          {(['chat', 'insights', 'graph'] as const).map((t) => (
            <button key={t} role="tab" className="tab" aria-selected={tab === t} onClick={() => { setFocusEntity(null); setTab(t) }}>
              {t === 'chat' ? 'Chat' : t === 'insights' ? 'Insights' : 'Graph explorer'}
            </button>
          ))}
        </div>
        <div className="tab-panel" role="tabpanel">
          {/* Chat stays mounted so a conversation survives switching tabs. */}
          <div className="tab-panel" style={tab === 'chat' ? undefined : { display: 'none' }}>
            <Chat disabled={!health?.neo4j} hasDocuments={documents.length > 0} />
          </div>
          {tab === 'insights' && (
            <Insights
              stats={stats}
              graph={graph}
              error={graphError}
              onOpenEntity={(name) => {
                setFocusEntity(name)
                setTab('graph')
              }}
            />
          )}
          {tab === 'graph' && (
            <GraphView
              data={graph}
              loading={!graph && !graphError}
              error={health && !health.neo4j ? 'Neo4j is unreachable' : graphError}
              initialSelected={focusEntity}
            />
          )}
        </div>
      </main>
    </div>
  )
}
