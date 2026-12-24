import { describe, expect, it } from 'vitest'
import type { Source } from './api/ask'
import {
  ENDED_EARLY_DETAIL,
  EXAMPLE_QUESTIONS,
  answerReducer,
  describeToolCall,
  initialAnswer,
  shortHeading,
  sourceKey,
  type AnswerAction,
} from './answer'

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
        { type: 'thread', threadId: 'thread-1' },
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
      threadId: 'thread-1',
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

describe('sourceKey', () => {
  it('tells apart chunks with the same index from different files of one repository', () => {
    const readme = sourceKey({ ...SOURCE, source_path: 'README', chunk_index: 1 })
    const docs = sourceKey({ ...SOURCE, source_path: 'docs/setup.md', chunk_index: 1 })

    expect(readme).not.toBe(docs)
  })

  it('is the same for the same chunk', () => {
    expect(sourceKey(SOURCE)).toBe(sourceKey({ ...SOURCE }))
  })
})

describe('stopping', () => {
  it('keeps the partial answer and marks it as stopped', () => {
    expect(replay({ type: 'start' }, { type: 'delta', text: 'Partial' }, { type: 'stopped' })).toMatchObject(
      { status: 'stopped', text: 'Partial' },
    )
  })

  it('does not change a finished answer', () => {
    const finished = replay({ type: 'start' }, { type: 'delta', text: 'Done' }, { type: 'done' })

    expect(answerReducer(finished, { type: 'stopped' })).toBe(finished)
  })
})

describe('ending the stream', () => {
  it('records an error when the stream closes before done or error', () => {
    expect(replay({ type: 'start' }, { type: 'delta', text: 'Half' }, { type: 'ended' })).toMatchObject({
      status: 'error',
      text: 'Half',
      error: ENDED_EARLY_DETAIL,
    })
  })

  it('does not change a finished, stopped or failed answer', () => {
    const finished = replay({ type: 'start' }, { type: 'done' })
    const stopped = replay({ type: 'start' }, { type: 'stopped' })
    const failed = replay({ type: 'start' }, { type: 'error', detail: 'max_tokens' })

    expect(answerReducer(finished, { type: 'ended' })).toBe(finished)
    expect(answerReducer(stopped, { type: 'ended' })).toBe(stopped)
    expect(answerReducer(failed, { type: 'ended' })).toBe(failed)
  })
})

describe('describeToolCall', () => {
  it('describes the copilot tools in plain words', () => {
    expect(describeToolCall({ name: 'search_docs', input: { query: 'build portal-server-lib' } })).toBe(
      'Searching the docs for “build portal-server-lib”',
    )
    expect(
      describeToolCall({ name: 'get_readme', input: { organization: 'platform-mesh', name: 'portal' } }),
    ).toBe('Reading the README of platform-mesh/portal')
    expect(
      describeToolCall({
        name: 'get_document',
        input: { organization: 'openmfp', name: 'portal-ui-lib', path: 'docs/readme-local-setup.md' },
      }),
    ).toBe('Reading docs/readme-local-setup.md of openmfp/portal-ui-lib')
  })

  it('falls back to the tool name for unknown tools', () => {
    expect(describeToolCall({ name: 'list_libraries', input: {} })).toBe('Calling list_libraries')
  })
})

describe('EXAMPLE_QUESTIONS', () => {
  it('offers short, distinct questions the backend accepts', () => {
    expect(new Set(EXAMPLE_QUESTIONS).size).toBe(EXAMPLE_QUESTIONS.length)
    expect(EXAMPLE_QUESTIONS.every((question) => question.length > 0 && question.length <= 2000)).toBe(true)
  })
})
