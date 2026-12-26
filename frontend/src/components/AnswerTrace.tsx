import type { AnswerMetrics } from '../api'

const base = (path: string) => path.split('/').pop() || path

/** What one answer was built from: the entities looked for, graph facts, community summaries and similar passages. */
export function AnswerTrace({ metrics }: { metrics: AnswerMetrics }) {
  const t = metrics.trace
  return (
    <div className="trace">
      {t.searched && (
        <p>
          <b>Searched for</b> {t.searched}
        </p>
      )}
      {t.entities.length > 0 && (
        <p>
          <b>Looked for</b> {t.entities.join(', ')}
        </p>
      )}
      {t.graph.length > 0 && (
        <div>
          <b>Found in the graph</b>
          <ul>
            {t.graph.map((g) => (
              <li key={g.entity}>
                {g.entity}: {g.relationships} relationships, {g.passages} source passages
              </li>
            ))}
          </ul>
        </div>
      )}
      {t.communities.length > 0 && (
        <p>
          <b>Topic summaries</b> {t.communities.length} used ({t.communities.reduce((n, c) => n + c.members, 0)} entities covered)
        </p>
      )}
      {t.semantic.length > 0 && (
        <div>
          <b>Similar passages</b>
          <ul>
            {t.semantic.map((s, i) => (
              <li key={i}>
                <span className="score" title="Cosine similarity to the question">
                  {Math.round(s.score * 100)}%
                </span>{' '}
                <span className="src">{base(s.source)}</span>: {s.preview}…
              </li>
            ))}
          </ul>
        </div>
      )}
      <p className="trace-foot">
        {t.context_chars.toLocaleString()} characters of context
        {t.truncated && <span className="warn"> · cut to fit the model window</span>}
      </p>
    </div>
  )
}
