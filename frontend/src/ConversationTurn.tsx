import { useEffect, useState } from 'react'
import { AnswerText } from './AnswerText'
import { describeToolCall, shortHeading } from './answer'
import type { Turn } from './conversation'

const COPIED_FEEDBACK_MS = 2000

export function ConversationTurn({ turn }: { turn: Turn }) {
  const { question, modelName, answer } = turn
  const [copied, setCopied] = useState(false)

  useEffect(() => {
    if (!copied) {
      return
    }
    const timer = setTimeout(() => setCopied(false), COPIED_FEEDBACK_MS)
    return () => clearTimeout(timer)
  }, [copied])

  async function copyAnswer() {
    await navigator.clipboard.writeText(answer.text)
    setCopied(true)
  }

  return (
    <article className="flex flex-col gap-3">
      <p className="self-end rounded-lg bg-slate-100 px-4 py-2 whitespace-pre-wrap text-slate-900">
        {question}
      </p>

      {answer.toolCalls.length > 0 && (
        <ul className="flex flex-col gap-1 text-sm text-slate-500">
          {answer.toolCalls.map((call, index) => (
            <li key={index}>{describeToolCall(call)}</li>
          ))}
        </ul>
      )}

      {answer.status === 'streaming' && !answer.text && (
        <p className="text-slate-500">Thinking…</p>
      )}

      {answer.text && (
        <div className="flex flex-col gap-2">
          <AnswerText markdown={answer.text} />
          <div className="flex items-center justify-end gap-3 text-sm text-slate-500">
            {modelName && <span className="mr-auto text-xs text-slate-400">{modelName}</span>}
            {answer.status === 'stopped' && <span>Stopped</span>}
            {answer.status !== 'streaming' && (
              <button
                type="button"
                onClick={() => void copyAnswer()}
                className="rounded-lg border border-slate-300 px-3 py-1 hover:bg-slate-100"
              >
                {copied ? 'Copied' : 'Copy answer'}
              </button>
            )}
          </div>
        </div>
      )}

      {answer.error && (
        <p role="alert" className="rounded-lg bg-red-50 p-4 text-red-800">
          {answer.error}
        </p>
      )}

      {answer.sources.length > 0 && (
        <details className="group rounded-lg border border-slate-200">
          <summary className="flex cursor-pointer list-none items-center gap-2 p-3 text-sm font-semibold uppercase tracking-wide text-slate-500 select-none">
            <span className="transition-transform group-open:rotate-90">›</span>
            Sources ({answer.sources.length})
          </summary>
          <ul className="flex flex-col gap-1 border-t border-slate-200 p-3 text-sm text-slate-700">
            {answer.sources.map((source) => (
              <li key={`${source.organization}/${source.repository}/${source.chunk_index}`}>
                <span className="font-medium">
                  {source.organization}/{source.repository}
                </span>{' '}
                › {shortHeading(source)}{' '}
                <span className="text-slate-400">({source.distance.toFixed(3)})</span>
              </li>
            ))}
          </ul>
        </details>
      )}
    </article>
  )
}
