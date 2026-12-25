import { useEffect, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { api, streamChat } from '../api'

interface Message {
  id: string
  role: 'user' | 'assistant'
  content: string
  status?: 'streaming' | 'done' | 'error' | 'stopped'
  searched?: string // set on a follow-up question: what was actually searched for
}

const SUGGESTIONS = [
  'Summarize everything in my documents',
  'Who are the key people and organizations mentioned?',
  'What are the main relationships between entities?',
]

interface ChatProps {
  disabled: boolean
  hasDocuments: boolean
  sessionId: string | null
  onSessionCreated: (id: string) => void
  onSessionsChanged: () => void
}

export function Chat({ disabled, hasDocuments, sessionId, onSessionCreated, onSessionsChanged }: ChatProps) {
  const [messages, setMessages] = useState<Message[]>([])
  const [input, setInput] = useState('')
  const abortRef = useRef<AbortController | null>(null)
  const endRef = useRef<HTMLDivElement>(null)
  const inputRef = useRef<HTMLTextAreaElement>(null)
  const streaming = messages.some((m) => m.status === 'streaming')
  // The parent remounts this component (new `key`) when the user opens another chat, so the
  // session to load is only the one present at mount. A session we create ourselves is live already.
  const [openedId] = useState(sessionId)
  useEffect(() => {
    if (!openedId) return
    let cancelled = false
    api
      .session(openedId)
      .then((s) => {
        if (!cancelled) setMessages(s.messages.map((m) => ({ id: m.id, role: m.role, content: m.content, status: m.status, searched: m.rewritten_query ?? undefined })))
      })
      .catch(() => {
        if (!cancelled) setMessages([{ id: 'load-error', role: 'assistant', content: 'This chat could not be loaded.', status: 'error' }])
      })
    return () => {
      cancelled = true
    }
  }, [openedId])

  useEffect(() => {
    endRef.current?.scrollIntoView({ block: 'end' })
  }, [messages])

  useEffect(() => () => abortRef.current?.abort(), [])

  function patch(id: string, update: (m: Message) => Partial<Message>) {
    setMessages((prev) => prev.map((m) => (m.id === id ? { ...m, ...update(m) } : m)))
  }

  async function ask(question: string) {
    const query = question.trim()
    if (!query || streaming || disabled) return
    setInput('')
    if (inputRef.current) inputRef.current.style.height = 'auto'
    let activeId = sessionId
    if (!activeId) {
      try {
        activeId = (await api.createSession()).id
      } catch {
        setMessages((prev) => [...prev, { id: crypto.randomUUID(), role: 'assistant', content: 'Could not start a chat. Is the API running?', status: 'error' }])
        return
      }
      onSessionCreated(activeId)
    }
    const answerId = crypto.randomUUID()
    const questionId = crypto.randomUUID()
    setMessages((prev) => [
      ...prev,
      { id: questionId, role: 'user', content: query },
      { id: answerId, role: 'assistant', content: '', status: 'streaming' },
    ])
    const controller = new AbortController()
    abortRef.current = controller
    await streamChat(
      query,
      {
        onToken: (t) => patch(answerId, (m) => ({ content: m.content + t })),
        onRewrite: (q) => patch(questionId, () => ({ searched: q })),
        onDone: () => patch(answerId, () => ({ status: 'done' })),
        onError: (msg) => patch(answerId, () => ({ status: 'error', content: msg })),
      },
      controller.signal,
      activeId,
    )
    abortRef.current = null
    onSessionsChanged()
    inputRef.current?.focus()
  }

  function stop() {
    abortRef.current?.abort()
    setMessages((prev) => prev.map((m) => (m.status === 'streaming' ? { ...m, status: 'stopped' } : m)))
  }

  return (
    <>
      <div className="messages">
        <div className="messages-inner">
          {messages.length === 0 ? (
            <div className="welcome">
              <h2>Ask your documents</h2>
              <p>
                {hasDocuments
                  ? 'Answers combine facts from the knowledge graph with summaries of related topics.'
                  : 'Add a document in the sidebar first, then ask anything about it.'}
              </p>
              {hasDocuments && (
                <div className="suggestions">
                  {SUGGESTIONS.map((s) => (
                    <button key={s} className="suggestion" onClick={() => ask(s)} disabled={disabled}>
                      {s}
                    </button>
                  ))}
                </div>
              )}
            </div>
          ) : (
            messages.map((m) => (
              <div key={m.id} className={`msg ${m.role}`}>
                <span className="msg-role">{m.role === 'user' ? 'You' : 'Anythings-OK'}</span>
                {m.role === 'user' ? (
                  <>
                    <div className="bubble">{m.content}</div>
                    {m.searched && <div className="searched">Searched for: {m.searched}</div>}
                  </>
                ) : m.status === 'error' ? (
                  <div className="bubble error">⚠ {m.content}</div>
                ) : m.status === 'streaming' && !m.content ? (
                  <div className="bubble thinking">Searching the graph…</div>
                ) : (
                  <div className="bubble">
                    <ReactMarkdown remarkPlugins={[remarkGfm]}>{m.content}</ReactMarkdown>
                    {m.status === 'streaming' && <span className="caret" aria-hidden />}
                    {m.status === 'stopped' && <p className="thinking">Stopped.</p>}
                  </div>
                )}
              </div>
            ))
          )}
          <div ref={endRef} />
        </div>
      </div>

      <div className="composer">
        <form
          onSubmit={(e) => {
            e.preventDefault()
            void ask(input)
          }}
        >
          <textarea
            ref={inputRef}
            rows={1}
            value={input}
            placeholder={disabled ? 'Waiting for the API…' : 'Ask a question about your documents'}
            aria-label="Question"
            disabled={disabled}
            onChange={(e) => {
              setInput(e.target.value)
              e.target.style.height = 'auto'
              e.target.style.height = `${e.target.scrollHeight}px`
            }}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
                e.preventDefault()
                void ask(input)
              }
            }}
          />
          {streaming ? (
            <button type="button" className="btn secondary" onClick={stop}>
              Stop
            </button>
          ) : (
            <button type="submit" className="btn" disabled={!input.trim() || disabled}>
              Ask
            </button>
          )}
        </form>
        <p className="composer-hint">Enter to send · Shift+Enter for a new line · Runs locally, nothing leaves this machine</p>
      </div>
    </>
  )
}
