import { CountUp } from './CountUp'
import { useEffect, useRef, useState } from 'react'
import { api, type DocumentInfo, type Health, type SessionSummary, type Stats, type UploadJob } from '../api'

const ACCEPT = '.pdf,.txt,.md,.docx,.pptx,.epub,.html,.csv,.xlsx,.json,.ipynb,.png,.jpg,.jpeg,.webp,.wav,.mp3,.m4a,.flac'
const POLL_MS = 1500

interface Props {
  health: Health | null
  healthError: string | null
  stats: Stats | null
  documents: DocumentInfo[]
  onGraphChanged: () => void
  sessions: SessionSummary[]
  activeSessionId: string | null
  onOpenSession: (id: string | null) => void
  onRenameSession: (id: string, title: string) => void
  onDeleteSession: (id: string) => void
}

function elapsed(job: UploadJob): string {
  const end = job.finished ?? Date.now() / 1000
  const s = Math.max(0, Math.round(end - job.started))
  return s < 60 ? `${s}s` : `${Math.floor(s / 60)}m ${s % 60}s`
}

function extension(name: string): string {
  const dot = name.lastIndexOf('.')
  return dot > 0 ? name.slice(dot + 1, dot + 5) : 'file'
}

const DAY = 86400

/** Today / Yesterday / Earlier, by the chat's last activity. */
function groupSessions(sessions: SessionSummary[]): [string, SessionSummary[]][] {
  const startOfToday = new Date().setHours(0, 0, 0, 0) / 1000
  const groups: Record<string, SessionSummary[]> = { Today: [], Yesterday: [], Earlier: [] }
  for (const s of sessions) {
    const key = s.updated_at >= startOfToday ? 'Today' : s.updated_at >= startOfToday - DAY ? 'Yesterday' : 'Earlier'
    groups[key].push(s)
  }
  return Object.entries(groups).filter(([, list]) => list.length > 0)
}

function Chats({ sessions, activeSessionId, onOpenSession, onRenameSession, onDeleteSession }: Pick<
  Props,
  'sessions' | 'activeSessionId' | 'onOpenSession' | 'onRenameSession' | 'onDeleteSession'
>) {
  const [filter, setFilter] = useState('')
  const shown = filter.trim() ? sessions.filter((s) => s.title.toLowerCase().includes(filter.trim().toLowerCase())) : sessions
  return (
    <section aria-label="Chats">
      <div className="section-head">
        <h2 className="section-title">Chats</h2>
        <button className="new-chat" onClick={() => onOpenSession(null)}>
          + New chat
        </button>
      </div>
      {sessions.length > 5 && (
        <input className="chat-filter" type="search" placeholder="Search chats…" aria-label="Search chats" value={filter} onChange={(e) => setFilter(e.target.value)} />
      )}
      {sessions.length === 0 ? (
        <p className="empty-note">Your conversations will be saved here.</p>
      ) : (
        <div className="chat-list">
          {groupSessions(shown).map(([label, list]) => (
            <div key={label}>
              <div className="chat-group">{label}</div>
              {list.map((s) => (
                <div key={s.id} className={`chat-item${s.id === activeSessionId ? ' active' : ''}`}>
                  <button className="chat-open" onClick={() => onOpenSession(s.id)} title={s.title}>
                    {s.title}
                  </button>
                  <button
                    className="icon-btn"
                    aria-label={`Rename ${s.title}`}
                    onClick={() => {
                      const title = window.prompt('Rename chat', s.title)
                      if (title?.trim()) onRenameSession(s.id, title.trim())
                    }}
                  >
                    ✎
                  </button>
                  <button
                    className="icon-btn"
                    aria-label={`Delete ${s.title}`}
                    onClick={() => {
                      if (window.confirm(`Delete "${s.title}"? This cannot be undone.`)) onDeleteSession(s.id)
                    }}
                  >
                    ✕
                  </button>
                </div>
              ))}
            </div>
          ))}
        </div>
      )}
    </section>
  )
}

export function Sidebar({
  health,
  healthError,
  stats,
  documents,
  onGraphChanged,
  sessions,
  activeSessionId,
  onOpenSession,
  onRenameSession,
  onDeleteSession,
}: Props) {
  return (
    <aside className="sidebar">
      <div className="brand">
        <div className="brand-mark" aria-hidden>
          AO
        </div>
        <div>
          <h1>Anythings-OK</h1>
          <p>Offline GraphRAG over your files</p>
        </div>
      </div>

      <Chats
        sessions={sessions}
        activeSessionId={activeSessionId}
        onOpenSession={onOpenSession}
        onRenameSession={onRenameSession}
        onDeleteSession={onDeleteSession}
      />

      <section aria-label="Status">
        <h2 className="section-title">Status</h2>
        <div className="status-list">
          <div className="status-row">
            <span className={`dot ${health ? 'ok' : healthError ? 'bad' : ''}`} />
            <span>{health ? 'API connected' : healthError ? 'API offline' : 'Connecting…'}</span>
          </div>
          {health && (
            <>
              <div className="status-row">
                <span className={`dot ${health.neo4j ? 'ok' : 'bad'}`} />
                <span>{health.neo4j ? 'Neo4j connected' : 'Neo4j unreachable'}</span>
              </div>
              <div className="status-row" title="CHAT_MODEL from .env">
                <span className="dot ok" />
                <span>Model: {health.models.chat}</span>
              </div>
            </>
          )}
        </div>
      </section>

      <section aria-label="Graph statistics">
        <h2 className="section-title">Knowledge graph</h2>
        <div className="stats">
          {(
            [
              ['Entities', stats?.entities],
              ['Relations', stats?.relationships],
              ['Communities', stats?.communities],
              ['Chunks', stats?.chunks],
            ] as const
          ).map(([label, value]) => (
            <div className="stat" key={label}>
              <b>
                <CountUp value={value} />
              </b>
              <span>{label}</span>
            </div>
          ))}
        </div>
      </section>

      <Uploads disabled={!health} onIngested={onGraphChanged} />

      <Documents documents={documents} onDeleted={onGraphChanged} />
    </aside>
  )
}

function Uploads({ disabled, onIngested }: { disabled: boolean; onIngested: () => void }) {
  const [jobs, setJobs] = useState<UploadJob[]>([])
  const [dragOver, setDragOver] = useState(false)
  const inputRef = useRef<HTMLInputElement>(null)

  const active = jobs.some((j) => j.status === 'pending' || j.status === 'processing')

  // Poll running jobs; refresh the graph when any finishes.
  useEffect(() => {
    if (!active) return
    const timer = setInterval(async () => {
      const running = jobs.filter((j) => j.status === 'pending' || j.status === 'processing')
      const updates = await Promise.all(running.map((j) => api.uploadStatus(j.job_id).catch(() => j)))
      setJobs((prev) => prev.map((j) => updates.find((u) => u.job_id === j.job_id) ?? j))
      if (updates.some((u) => u.status === 'done' || u.status === 'error')) onIngested()
    }, POLL_MS)
    return () => clearInterval(timer)
  }, [active, jobs, onIngested])

  async function addFiles(files: FileList | null) {
    if (!files?.length) return
    for (const file of Array.from(files)) {
      try {
        const job = await api.upload(file)
        setJobs((prev) => [job, ...prev])
      } catch (e) {
        const now = Date.now() / 1000
        setJobs((prev) => [
          { job_id: crypto.randomUUID(), status: 'error', filename: file.name, stage: '', doc_id: null,
            error: (e as Error).message, started: now, finished: now },
          ...prev,
        ])
      }
    }
  }

  return (
    <section aria-label="Upload">
      <h2 className="section-title">
        Add documents
        {jobs.some((j) => j.status === 'done' || j.status === 'error') && (
          <button className="icon-btn" onClick={() => setJobs((p) => p.filter((j) => j.status !== 'done' && j.status !== 'error'))}>
            Clear
          </button>
        )}
      </h2>
      <button
        type="button"
        className={`dropzone ${dragOver ? 'over' : ''}`}
        disabled={disabled}
        onClick={() => inputRef.current?.click()}
        onDragOver={(e) => {
          e.preventDefault()
          setDragOver(true)
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault()
          setDragOver(false)
          void addFiles(e.dataTransfer.files)
        }}
      >
        <strong>Choose files</strong> or drop them here
        <small>Documents, images and audio</small>
      </button>
      <input
        ref={inputRef}
        type="file"
        multiple
        accept={ACCEPT}
        hidden
        onChange={(e) => {
          void addFiles(e.target.files)
          e.target.value = ''
        }}
      />
      {jobs.length > 0 && (
        <div className="jobs" aria-live="polite">
          {jobs.map((job) => (
            <div key={job.job_id} className={`job ${job.status}`}>
              <div className="job-head">
                <span className="job-name">{job.filename}</span>
                <span>{elapsed(job)}</span>
              </div>
              <div className="job-meta">
                {job.status === 'done' && '✓ Added to the graph'}
                {job.status === 'error' && `Failed: ${job.error}`}
                {(job.status === 'pending' || job.status === 'processing') && job.stage}
              </div>
              {(job.status === 'pending' || job.status === 'processing') && (
                <div className="progress">
                  <i />
                </div>
              )}
            </div>
          ))}
        </div>
      )}
    </section>
  )
}

function Documents({ documents, onDeleted }: { documents: DocumentInfo[]; onDeleted: () => void }) {
  const [confirming, setConfirming] = useState<string | null>(null)
  const [busy, setBusy] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  async function remove(docId: string) {
    if (confirming !== docId) {
      setConfirming(docId)
      return
    }
    setBusy(docId)
    setError(null)
    try {
      await api.deleteDocument(docId)
      onDeleted()
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(null)
      setConfirming(null)
    }
  }

  return (
    <section aria-label="Documents">
      <h2 className="section-title">Documents ({documents.length})</h2>
      {error && <p className="notice">{error}</p>}
      {documents.length === 0 ? (
        <p className="empty">No documents yet. Add one above to build the graph.</p>
      ) : (
        <ul className="doc-list">
          {documents.map((doc) => (
            <li key={doc.doc_id} className="doc" onMouseLeave={() => confirming === doc.doc_id && setConfirming(null)}>
              <span className="doc-icon">{extension(doc.name)}</span>
              <span className="doc-name" title={doc.name}>
                {doc.name}
              </span>
              <button
                className={`icon-btn ${confirming === doc.doc_id ? 'confirm' : ''}`}
                onClick={() => remove(doc.doc_id)}
                disabled={busy === doc.doc_id}
                aria-label={confirming === doc.doc_id ? `Confirm delete ${doc.name}` : `Delete ${doc.name}`}
              >
                {busy === doc.doc_id ? '…' : confirming === doc.doc_id ? 'Delete?' : '✕'}
              </button>
            </li>
          ))}
        </ul>
      )}
    </section>
  )
}
