import { type FormEvent, useEffect, useReducer, useRef, useState } from 'react'
import { askStream } from './api/ask'
import { EXAMPLE_QUESTIONS } from './answer'
import {
  conversationReducer,
  initialConversation,
  isStreaming,
  threadOf,
} from './conversation'
import { ConversationTurn } from './ConversationTurn'

interface PendingAnswer {
  turnId: number
  controller: AbortController
}

function App() {
  const [question, setQuestion] = useState('')
  const [conversation, dispatch] = useReducer(conversationReducer, initialConversation)
  const pending = useRef<PendingAnswer | null>(null)
  const lastTurnId = useRef(0)
  const threadEnd = useRef<HTMLDivElement>(null)

  const streaming = isStreaming(conversation)
  const turnCount = conversation.turns.length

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
    dispatch({ type: 'ask', turnId, question: text })
    setQuestion('')
    try {
      for await (const askEvent of askStream(text, threadId, controller.signal)) {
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
        <div className="mx-auto flex max-w-3xl items-center justify-between gap-4 px-8 py-4">
          <div className="flex flex-col gap-1">
            <h1 className="text-3xl font-semibold text-slate-900">OpenMFP Copilot</h1>
            <p className="text-slate-600">
              Ask questions about the OpenMFP and Platform Mesh libraries.
            </p>
          </div>
          {turnCount > 0 && (
            <button
              type="button"
              onClick={startNewConversation}
              className="shrink-0 rounded-lg border border-slate-300 px-4 py-2 font-medium text-slate-700 hover:bg-slate-100"
            >
              New conversation
            </button>
          )}
        </div>
      </header>

      <main className="flex-1 overflow-y-auto">
        <div className="mx-auto flex max-w-3xl flex-col gap-10 px-8 py-6">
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
        <form onSubmit={submit} className="mx-auto flex max-w-3xl flex-col gap-3 px-8 py-4">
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
            placeholder={
              turnCount > 0
                ? 'Ask a follow-up question…'
                : 'How do I configure authentication for the portal server?'
            }
            className="w-full resize-y rounded-lg border border-slate-300 p-3 text-slate-900 shadow-sm focus:border-slate-500 focus:outline-none"
          />
          <div className="flex justify-end gap-2">
            {streaming && (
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
              disabled={!question.trim() || streaming}
              className="rounded-lg bg-slate-900 px-4 py-2 font-medium text-white disabled:cursor-not-allowed disabled:bg-slate-400"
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
