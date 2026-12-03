import { describe, expect, it } from 'vitest'
import {
  type ConversationAction,
  conversationReducer,
  historyOf,
  initialConversation,
  isStreaming,
} from './conversation'

function replay(...actions: ConversationAction[]) {
  return actions.reduce(conversationReducer, initialConversation)
}

function answered(turnId: number, question: string, text: string): ConversationAction[] {
  return [
    { type: 'ask', turnId, question },
    { type: 'answer', turnId, action: { type: 'delta', text } },
    { type: 'answer', turnId, action: { type: 'done' } },
  ]
}

describe('conversationReducer', () => {
  it('adds a streaming turn for each question', () => {
    const state = replay({ type: 'ask', turnId: 1, question: 'What is portal-ui-lib?' })

    expect(state.turns).toEqual([
      {
        id: 1,
        question: 'What is portal-ui-lib?',
        answer: { status: 'streaming', text: '', sources: [], toolCalls: [], error: null },
      },
    ])
    expect(isStreaming(state)).toBe(true)
  })

  it('applies answer events only to their own turn', () => {
    const state = replay(
      ...answered(1, 'What is portal-ui-lib?', 'It builds portals.'),
      { type: 'ask', turnId: 2, question: 'How do I configure it?' },
      { type: 'answer', turnId: 2, action: { type: 'delta', text: 'Set the theme.' } },
    )

    expect(state.turns.map((turn) => [turn.answer.status, turn.answer.text])).toEqual([
      ['done', 'It builds portals.'],
      ['streaming', 'Set the theme.'],
    ])
  })

  it('ignores events for a turn that no longer exists', () => {
    const state = replay(
      { type: 'ask', turnId: 1, question: 'What is portal-ui-lib?' },
      { type: 'reset' },
      { type: 'answer', turnId: 1, action: { type: 'delta', text: 'late' } },
    )

    expect(state).toEqual(initialConversation)
    expect(isStreaming(state)).toBe(false)
  })
})

describe('historyOf', () => {
  it('sends finished and stopped answers, oldest first, and skips failed and empty ones', () => {
    const state = replay(
      ...answered(1, 'What is portal-ui-lib?', 'It builds portals.'),
      { type: 'ask', turnId: 2, question: 'And the server lib?' },
      { type: 'answer', turnId: 2, action: { type: 'failed', detail: 'Failed to fetch' } },
      { type: 'ask', turnId: 3, question: 'How do I build it?' },
      { type: 'answer', turnId: 3, action: { type: 'delta', text: 'Run npm' } },
      { type: 'answer', turnId: 3, action: { type: 'stopped' } },
      { type: 'ask', turnId: 4, question: 'Which Node.js version?' },
      { type: 'answer', turnId: 4, action: { type: 'stopped' } },
    )

    expect(historyOf(state.turns)).toEqual([
      { question: 'What is portal-ui-lib?', answer: 'It builds portals.' },
      { question: 'How do I build it?', answer: 'Run npm' },
    ])
  })

  it('does not send the answer that is still streaming', () => {
    const state = replay(
      { type: 'ask', turnId: 1, question: 'What is portal-ui-lib?' },
      { type: 'answer', turnId: 1, action: { type: 'delta', text: 'It' } },
    )

    expect(historyOf(state.turns)).toEqual([])
  })
})
