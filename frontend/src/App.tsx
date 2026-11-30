import { type FormEvent, useEffect, useReducer, useRef, useState } from 'react'
import { askStream } from './api/ask'
import { AnswerText } from './AnswerText'
import {
  EXAMPLE_QUESTIONS,
  answerReducer,
  describeToolCall,
  initialAnswer,
  shortHeading,
} from './answer'

const COPIED_FEEDBACK_MS = 2000

function App() {
  const [question, setQuestion] = useState('')
  const [answer, dispatch] = useReducer(answerReducer, initialAnswer)
  const pending = useRef<AbortController | null>(null)

  const [copied, setCopied] = useState(false)

  useEffect(() => {
    if (!copied) {
      return
    }
    const timer = setTimeout(() => setCopied(false), COPIED_FEEDBACK_MS)
    return () => clearTimeout(timer)
  }, [copied])

  function stop() {
    pending.current?.abort()
    dispatch({ type: 'stopped' })
  }

  async function copyAnswer() {
    await navigator.clipboard.writeText(answer.text)
    setCopied(true)
  }

  function askExample(example: string) {
    setQuestion(example)
    void ask(example)
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    await ask(question.trim())
  }

  async function ask(text: string) {
    if (!text) {
      return
    }
    pending.current?.abort()
    const controller = new AbortController()
    pending.current = controller
    dispatch({ type: 'start' })
    try {
      for await (const askEvent of askStream(text, controller.signal)) {
        dispatch(askEvent)
      }
    } catch (error) {
      if (!controller.signal.aborted) {
        dispatch({ type: 'failed', detail: error instanceof Error ? error.message : String(error) })
      }
    }
  }

  return (
    <main className="mx-auto flex min-h-screen max-w-3xl flex-col gap-6 p-8">
      <header className="flex flex-col gap-1">
        <h1 className="text-3xl font-semibold text-slate-900">OpenMFP Copilot</h1>
        <p className="text-slate-600">
          Ask questions about the OpenMFP and Platform Mesh libraries.
        </p>
      </header>

      <form onSubmit={submit} className="flex flex-col gap-3">
        <label htmlFor="question" className="sr-only">
          Question
        </label>
        <textarea
          id="question"
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === 'Enter' && !event.shiftKey) {
              event.preventDefault()
              event.currentTarget.form?.requestSubmit()
            }
          }}
          rows={3}
          placeholder="How do I configure authentication for the portal server?"
          className="w-full resize-y rounded-lg border border-slate-300 p-3 text-slate-900 shadow-sm focus:border-slate-500 focus:outline-none"
        />
        <div className="flex justify-end gap-2">
          {answer.status === 'streaming' && (
            <button
              type="button"
              onClick={stop}
              className="rounded-lg border border-slate-300 px-4 py-2 font-medium text-slate-700 hover:bg-slate-100"
            >
              Stop
            </button>
          )}
          <button
            type="submit"
            disabled={!question.trim()}
            className="rounded-lg bg-slate-900 px-4 py-2 font-medium text-white disabled:cursor-not-allowed disabled:bg-slate-400"
          >
            {answer.status === 'streaming' ? 'Ask again' : 'Ask'}
          </button>
        </div>
      </form>

      {answer.status === 'idle' && (
        <section className="flex flex-col gap-2">
          <h2 className="text-sm font-semibold uppercase tracking-wide text-slate-500">
            Try one of these
          </h2>
          <div className="flex flex-wrap gap-2">
            {EXAMPLE_QUESTIONS.map((example) => (
              <button
                key={example}
                type="button"
                onClick={() => askExample(example)}
                className="rounded-full border border-slate-300 px-3 py-1 text-left text-sm text-slate-700 hover:bg-slate-100"
              >
                {example}
              </button>
            ))}
          </div>
        </section>
      )}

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
    </main>
  )
}

export default App
