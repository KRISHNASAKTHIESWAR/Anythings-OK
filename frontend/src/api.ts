// Typed client for the FastAPI backend (api/main.py). All paths go through the Vite proxy.

export interface Health {
  status: string
  neo4j: boolean
  models: { chat: string; extract: string; vision: string }
}

export interface Stats {
  entities: number
  chunks: number
  relationships: number
  communities: number
  embedded_chunks?: number
}

export interface DocumentInfo {
  doc_id: string
  source: string
  name: string
}

export type JobStatus = 'pending' | 'processing' | 'done' | 'error'

export interface UploadJob {
  job_id: string
  status: JobStatus
  filename: string
  stage: string
  doc_id: string | null
  error: string | null
  started: number
  finished: number | null
}

export interface SessionSummary {
  id: string
  title: string
  parent_session_id: string | null
  created_at: number
  updated_at: number
  message_count: number
}

export interface AnswerMetrics {
  /** prompt and completion come from the model; `exact` is false when only an estimate was possible */
  tokens: { prompt: number; completion: number; total: number; limit: number; exact: boolean }
  speed: { tokens_per_s: number | null }
  timing: { rewrite_s?: number; retrieval_s?: number; first_token_s?: number; total_s?: number }
  /** estimated tokens per part of the prompt */
  breakdown: Record<string, number>
  trace: {
    searched: string | null
    entities: string[]
    graph: { entity: string; relationships: number; passages: number }[]
    communities: { id: string | number; members: number }[]
    semantic: { source: string; score: number; preview: string }[]
    context_chars: number
    truncated: boolean
  }
}

export interface StoredMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  status: 'streaming' | 'done' | 'error' | 'stopped'
  /** For a follow-up question: the standalone version that was actually searched for. */
  rewritten_query?: string | null
  metrics?: AnswerMetrics | null
}

export interface SessionDetail extends Omit<SessionSummary, 'message_count'> {
  messages: StoredMessage[]
}

export interface GraphData {
  entities: { name: string; type: string | null }[]
  relationships: { source: string; target: string; relation: string | null }[]
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, init)
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`
    try {
      const body = await res.json()
      if (body?.detail) detail = String(body.detail)
    } catch {
      /* body was not JSON */
    }
    throw new Error(detail)
  }
  return res.json() as Promise<T>
}

export const api = {
  health: () => request<Health>('/api/health'),
  stats: () => request<Stats>('/api/stats'),
  documents: () => request<{ documents: DocumentInfo[] }>('/api/documents').then((r) => r.documents),
  deleteDocument: (docId: string) =>
    request<{ status: string }>(`/api/documents/${encodeURIComponent(docId)}`, { method: 'DELETE' }),
  graph: () => request<GraphData>('/api/graph'),
  sessions: () => request<{ sessions: SessionSummary[] }>('/api/sessions').then((r) => r.sessions),
  createSession: () => request<SessionSummary>('/api/sessions', { method: 'POST' }),
  session: (id: string) => request<SessionDetail>(`/api/sessions/${id}`),
  renameSession: (id: string, title: string) =>
    request<{ status: string }>(`/api/sessions/${id}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title }),
    }),
  deleteSession: (id: string) => request<{ status: string }>(`/api/sessions/${id}`, { method: 'DELETE' }),
  upload: (file: File) => {
    const body = new FormData()
    body.append('file', file)
    return request<UploadJob>('/api/upload', { method: 'POST', body })
  },
  uploadStatus: (jobId: string) => request<UploadJob>(`/api/upload/status/${jobId}`),
}

export interface ChatHandlers {
  onToken: (token: string) => void
  /** A follow-up question was rewritten into a standalone one before searching. */
  onRewrite?: (query: string) => void
  /** Tokens, speed, timing and sources of the finished answer. */
  onMetrics?: (metrics: AnswerMetrics) => void
  onDone: () => void
  onError: (message: string) => void
}

/** POST a question and read the Server-Sent Events stream of answer tokens. */
export async function streamChat(
  query: string,
  handlers: ChatHandlers,
  signal?: AbortSignal,
  sessionId?: string | null,
): Promise<void> {
  let res: Response
  try {
    res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query, session_id: sessionId ?? null }),
      signal,
    })
  } catch (e) {
    if ((e as Error).name !== 'AbortError') handlers.onError('Could not reach the API. Is it running on :8000?')
    return
  }
  if (!res.ok || !res.body) {
    handlers.onError(`Chat request failed (${res.status})`)
    return
  }

  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  try {
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })
      let sep: number
      while ((sep = buffer.indexOf('\n\n')) !== -1) {
        const block = buffer.slice(0, sep)
        buffer = buffer.slice(sep + 2)
        let event = 'message'
        let data = ''
        for (const line of block.split('\n')) {
          if (line.startsWith('event:')) event = line.slice(6).trim()
          else if (line.startsWith('data:')) data += line.slice(5).trim()
        }
        const payload = data ? JSON.parse(data) : null
        if (event === 'token') handlers.onToken(payload as string)
        else if (event === 'rewrite') handlers.onRewrite?.(payload as string)
        else if (event === 'metrics') handlers.onMetrics?.(payload as AnswerMetrics)
        else if (event === 'done') return handlers.onDone()
        else if (event === 'error') return handlers.onError(String(payload))
      }
    }
    handlers.onDone()
  } catch (e) {
    if ((e as Error).name !== 'AbortError') handlers.onError((e as Error).message)
  }
}
