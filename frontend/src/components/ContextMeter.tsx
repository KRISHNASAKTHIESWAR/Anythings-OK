import type { AnswerMetrics } from '../api'

const LABELS: Record<string, string> = {
  question: 'Your question',
  history: 'Earlier in this chat',
  graph: 'Graph facts',
  semantic: 'Similar passages',
  communities: 'Topic summaries',
  instructions: 'Instructions',
}

/** How much of the model's context window the latest answer used. */
export function ContextMeter({ metrics }: { metrics: AnswerMetrics }) {
  const { total, limit, prompt, completion, exact } = metrics.tokens
  const pct = Math.min(100, Math.round((total / limit) * 100))
  const level = pct >= 85 ? 'high' : pct >= 60 ? 'mid' : 'low'
  const parts = Object.entries(metrics.breakdown).filter(([, n]) => n > 0)
  const widest = Math.max(1, ...parts.map(([, n]) => n))
  return (
    <div className="meter" tabIndex={0} aria-label={`Context used by the last answer: ${total} of ${limit} tokens`}>
      <div className="meter-line">
        <span>Context</span>
        <div className="meter-bar">
          <div className={`meter-fill ${level}`} style={{ width: `${pct}%` }} />
        </div>
        <span>
          {total.toLocaleString()} / {limit.toLocaleString()} tokens
        </span>
      </div>
      <div className="meter-pop" role="tooltip">
        <p className="meter-title">
          Last answer: {prompt.toLocaleString()} tokens read{exact ? '' : ' (estimated)'}, {completion.toLocaleString()} written
        </p>
        {parts.map(([k, n]) => (
          <div className="meter-row" key={k}>
            <span>{LABELS[k] ?? k}</span>
            <div className="meter-bar small">
              <div className="meter-fill low" style={{ width: `${(n / widest) * 100}%` }} />
            </div>
            <span>≈{n.toLocaleString()}</span>
          </div>
        ))}
        <p className="meter-note">The totals come from the model. The split of the prompt is an estimate (about four characters per token).</p>
      </div>
    </div>
  )
}
