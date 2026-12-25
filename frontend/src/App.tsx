import { type FormEvent, useEffect, useReducer, useRef, useState } from 'react'
import { askStream } from './api/ask'
import {
  chooseModel,
  describeModel,
  fetchModels,
  type ModelCatalog,
  SELECTED_MODEL_KEY,
} from './api/models'
import { EXAMPLE_QUESTIONS } from './answer'
import {
  conversationReducer,
  initialConversation,
  isStreaming,
  threadOf,
} from './conversation'
import { ConversationTurn } from './ConversationTurn'
import {
  DEFAULT_FONT_SCALE,
  FONT_SCALE_KEY,
  isLargestFontScale,
  isSmallestFontScale,
  readFontScale,
  stepFontScale,
} from './font-scale'
import { usePortalContext } from './portal/usePortalContext'

interface PendingAnswer {
  turnId: number
  controller: AbortController
}

interface AppProps {
  embedded?: boolean
}

function App({ embedded = false }: AppProps) {
  const portal = usePortalContext(embedded)
  const [question, setQuestion] = useState('')
  const [conversation, dispatch] = useReducer(conversationReducer, initialConversation)
  const pending = useRef<PendingAnswer | null>(null)
  const lastTurnId = useRef(0)
  const threadEnd = useRef<HTMLDivElement>(null)
  const [catalog, setCatalog] = useState<ModelCatalog | null>(null)
  const [model, setModel] = useState<string | null>(null)
  const [fontScale, setFontScale] = useState(() =>
    embedded ? readFontScale(globalThis.localStorage?.getItem(FONT_SCALE_KEY) ?? null) : DEFAULT_FONT_SCALE,
  )

  const streaming = isStreaming(conversation)
  const turnCount = conversation.turns.length
  const gutter = embedded ? 'px-4' : 'px-8'
  const buttonSize = embedded ? 'px-3 py-2 text-sm' : 'px-4 py-2'
  const secondaryButton = `rounded-lg border border-slate-300 font-medium text-slate-700 hover:bg-slate-100 disabled:cursor-not-allowed disabled:text-slate-400 ${buttonSize}`

  useEffect(() => {
    const controller = new AbortController()
    fetchModels(controller.signal)
      .then((loaded) => {
        setCatalog(loaded)
        setModel(chooseModel(loaded, localStorage.getItem(SELECTED_MODEL_KEY)))
      })
      .catch(() => setCatalog(null))
    return () => controller.abort()
  }, [])

  useEffect(() => {
    if (embedded) {
      document.documentElement.style.fontSize = `${fontScale * 100}%`
    }
  }, [embedded, fontScale])

  function changeFontScale(direction: 1 | -1) {
    const next = stepFontScale(fontScale, direction)
    setFontScale(next)
    localStorage.setItem(FONT_SCALE_KEY, String(next))
  }

  function selectModel(id: string) {
    setModel(id)
    localStorage.setItem(SELECTED_MODEL_KEY, id)
  }

  useEffect(() => {
    if (turnCount > 0) {
      threadEnd.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
    }
  }, [turnCount])

  function stop() {
    const current = pending.current
    if (!current) {
      return
    }
    current.controller.abort()
    dispatch({ type: 'answer', turnId: current.turnId, action: { type: 'stopped' } })
  }

  function startNewConversation() {
    pending.current?.controller.abort()
    pending.current = null
    dispatch({ type: 'reset' })
    setQuestion('')
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    await ask(question.trim())
  }

  async function ask(text: string) {
    if (!text || streaming) {
      return
    }
    const threadId = threadOf(conversation.turns)
    const turnId = ++lastTurnId.current
    const controller = new AbortController()
    pending.current = { turnId, controller }
    const modelName = catalog?.models.find((option) => option.id === model)?.name
    dispatch({ type: 'ask', turnId, question: text, modelName })
    setQuestion('')
    try {
      for await (const askEvent of askStream(text, threadId, model, controller.signal, portal)) {
        dispatch({ type: 'answer', turnId, action: askEvent })
      }
      dispatch({ type: 'answer', turnId, action: { type: 'ended' } })
    } catch (error) {
      if (!controller.signal.aborted) {
        dispatch({
          type: 'answer',
          turnId,
          action: { type: 'failed', detail: error instanceof Error ? error.message : String(error) },
        })
      }
    } finally {
      if (pending.current?.controller === controller) {
        pending.current = null
      }
    }
  }

  return (
    <div className="flex h-dvh flex-col">
      <header className="border-b border-slate-200">
        <div
          className={`mx-auto flex max-w-3xl items-center justify-between gap-4 ${gutter} ${embedded ? 'py-2' : 'py-4'}`}
        >
          {!embedded && (
            <div className="flex flex-col gap-1">
              <h1 className="text-3xl font-semibold text-slate-900">Platform Mesh Copilot</h1>
              <p className="text-slate-600">
                Ask questions about the OpenMFP and Platform Mesh libraries.
              </p>
            </div>
          )}
          {embedded && (
            <div role="group" aria-label="Text size" className="flex gap-1">
              <button
                type="button"
                title="Smaller text"
                aria-label="Smaller text"
                onClick={() => changeFontScale(-1)}
                disabled={isSmallestFontScale(fontScale)}
                className={secondaryButton}
              >
                A−
              </button>
              <button
                type="button"
                title="Larger text"
                aria-label="Larger text"
                onClick={() => changeFontScale(1)}
                disabled={isLargestFontScale(fontScale)}
                className={secondaryButton}
              >
                A+
              </button>
            </div>
          )}
          {turnCount > 0 && (
            <button
              type="button"
              onClick={startNewConversation}
              className={`ml-auto shrink-0 ${secondaryButton}`}
            >
              New conversation
            </button>
          )}
        </div>
      </header>

      <main className="flex-1 overflow-y-auto">
        <div className={`mx-auto flex max-w-3xl flex-col ${embedded ? 'gap-6 py-4' : 'gap-10 py-6'} ${gutter}`}>
          {turnCount === 0 ? (
            <section className="flex flex-col gap-2">
              <h2 className="text-sm font-semibold uppercase tracking-wide text-slate-500">
                Try one of these
              </h2>
              <div className="flex flex-wrap gap-2">
                {EXAMPLE_QUESTIONS.map((example) => (
                  <button
                    key={example}
                    type="button"
                    onClick={() => void ask(example)}
                    className="rounded-full border border-slate-300 px-3 py-1 text-left text-sm text-slate-700 hover:bg-slate-100"
                  >
                    {example}
                  </button>
                ))}
              </div>
            </section>
          ) : (
            conversation.turns.map((turn) => <ConversationTurn key={turn.id} turn={turn} />)
          )}
          <div ref={threadEnd} />
        </div>
      </main>

      <footer className="border-t border-slate-200">
        <form onSubmit={submit} className={`mx-auto flex max-w-3xl flex-col gap-3 py-4 ${gutter}`}>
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
            rows={embedded ? 2 : 3}
            placeholder={
              turnCount > 0
                ? 'Ask a follow-up question…'
                : 'How do I configure authentication for the portal server?'
            }
            className="w-full resize-y rounded-lg border border-slate-300 p-3 text-slate-900 shadow-sm focus:border-slate-500 focus:outline-none"
          />
          <div className="flex items-center justify-end gap-2">
            {catalog && model && (
              <>
                <label htmlFor="model" className="sr-only">
                  Model
                </label>
                <select
                  id="model"
                  value={model}
                  onChange={(event) => selectModel(event.target.value)}
                  disabled={streaming}
                  className="mr-auto rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-700 disabled:cursor-not-allowed disabled:text-slate-400"
                >
                  {catalog.models.map((option) => (
                    <option key={option.id} value={option.id}>
                      {describeModel(option)}
                    </option>
                  ))}
                </select>
              </>
            )}
            {streaming && (
              <button
                type="button"
                onClick={stop}
                className={secondaryButton}
              >
                Stop
              </button>
            )}
            <button
              type="submit"
              disabled={!question.trim() || streaming}
              className={`rounded-lg bg-slate-900 font-medium text-white disabled:cursor-not-allowed disabled:bg-slate-400 ${buttonSize}`}
            >
              Ask
            </button>
          </div>
        </form>
      </footer>
    </div>
  )
}

export default App
