import { describe, expect, it } from 'vitest'
import type { Source } from './api/ask'
import { answerReducer, initialAnswer, shortHeading, type AnswerAction } from './answer'

const SOURCE: Source = {
  organization: 'platform-mesh',
  repository: 'portal-server-lib',
  source_path: 'README',
  chunk_index: 2,
  heading: 'platform-mesh/portal-server-lib > Portal Server Library > Build',
  distance: 0.519,
}

function replay(...actions: AnswerAction[]) {
  return actions.reduce(answerReducer, initialAnswer)
}

describe('answerReducer', () => {
  it('builds the answer from a full stream', () => {
    expect(
      replay(
        { type: 'start' },
        { type: 'sources', sources: [SOURCE] },
        { type: 'tool_call', name: 'search_docs', input: { query: 'build' } },
        { type: 'delta', text: 'Run ' },
        { type: 'delta', text: 'npm run build.' },
        { type: 'done' },
      ),
    ).toEqual({
      status: 'done',
      text: 'Run npm run build.',
      sources: [SOURCE],
      toolCalls: [{ name: 'search_docs', input: { query: 'build' } }],
      error: null,
    })
  })

  it('clears the previous answer when a new question starts', () => {
    const previous = replay({ type: 'start' }, { type: 'delta', text: 'old' }, { type: 'done' })

    expect(answerReducer(previous, { type: 'start' })).toEqual({
      ...initialAnswer,
      status: 'streaming',
    })
  })

  it('keeps the partial answer and records stream errors and request failures', () => {
    expect(
      replay({ type: 'start' }, { type: 'delta', text: 'Part' }, { type: 'error', detail: 'max_tokens' }),
    ).toMatchObject({ status: 'error', text: 'Part', error: 'max_tokens' })
    expect(replay({ type: 'start' }, { type: 'failed', detail: 'Failed to fetch' })).toMatchObject({
      status: 'error',
      error: 'Failed to fetch',
    })
  })
})

describe('shortHeading', () => {
  it('drops the organization and repository prefix', () => {
    expect(shortHeading(SOURCE)).toBe('Portal Server Library > Build')
  })
})
