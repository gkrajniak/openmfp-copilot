import { describe, expect, it } from 'vitest'
import {
  type ConversationAction,
  conversationReducer,
  initialConversation,
  isStreaming,
  threadOf,
} from './conversation'

const THREAD_ID = '6f1c2a4e-1d2b-4c3d-9e8f-0a1b2c3d4e5f'

function replay(...actions: ConversationAction[]) {
  return actions.reduce(conversationReducer, initialConversation)
}

function answered(turnId: number, question: string, text: string): ConversationAction[] {
  return [
    { type: 'ask', turnId, question },
    { type: 'answer', turnId, action: { type: 'thread', threadId: THREAD_ID } },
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
        modelName: null,
        answer: {
          status: 'streaming',
          text: '',
          sources: [],
          toolCalls: [],
          error: null,
          threadId: null,
        },
      },
    ])
    expect(isStreaming(state)).toBe(true)
  })

  it('keeps the name of the model chosen for the question', () => {
    const state = replay({
      type: 'ask',
      turnId: 1,
      question: 'What is portal-ui-lib?',
      modelName: 'Claude Sonnet 5.5',
    })

    expect(state.turns[0].modelName).toBe('Claude Sonnet 5.5')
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

describe('threadOf', () => {
  it('starts a new thread before the first question', () => {
    expect(threadOf(initialConversation.turns)).toBeNull()
  })

  it('continues the thread of a finished answer', () => {
    const state = replay(
      ...answered(1, 'What is portal-ui-lib?', 'It builds portals.'),
      { type: 'ask', turnId: 2, question: 'And the server lib?' },
      { type: 'answer', turnId: 2, action: { type: 'thread', threadId: THREAD_ID } },
      { type: 'answer', turnId: 2, action: { type: 'failed', detail: 'Failed to fetch' } },
    )

    expect(threadOf(state.turns)).toBe(THREAD_ID)
  })

  it('continues the thread of an answer stopped after some text', () => {
    const state = replay(
      { type: 'ask', turnId: 1, question: 'How do I build it?' },
      { type: 'answer', turnId: 1, action: { type: 'thread', threadId: THREAD_ID } },
      { type: 'answer', turnId: 1, action: { type: 'delta', text: 'Run npm' } },
      { type: 'answer', turnId: 1, action: { type: 'stopped' } },
    )

    expect(threadOf(state.turns)).toBe(THREAD_ID)
  })

  it('starts a new thread when the first answer failed, was stopped without text or is still streaming', () => {
    const failed = replay(
      { type: 'ask', turnId: 1, question: 'What is portal-ui-lib?' },
      { type: 'answer', turnId: 1, action: { type: 'thread', threadId: THREAD_ID } },
      { type: 'answer', turnId: 1, action: { type: 'error', detail: 'too many tool calls' } },
    )
    const stoppedEarly = replay(
      { type: 'ask', turnId: 1, question: 'What is portal-ui-lib?' },
      { type: 'answer', turnId: 1, action: { type: 'thread', threadId: THREAD_ID } },
      { type: 'answer', turnId: 1, action: { type: 'stopped' } },
    )
    const streaming = replay(
      { type: 'ask', turnId: 1, question: 'What is portal-ui-lib?' },
      { type: 'answer', turnId: 1, action: { type: 'thread', threadId: THREAD_ID } },
      { type: 'answer', turnId: 1, action: { type: 'delta', text: 'It' } },
    )

    expect(threadOf(failed.turns)).toBeNull()
    expect(threadOf(stoppedEarly.turns)).toBeNull()
    expect(threadOf(streaming.turns)).toBeNull()
  })
})
