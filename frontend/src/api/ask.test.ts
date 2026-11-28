import { describe, expect, it } from 'vitest'
import { toAskEvent } from './ask'

describe('toAskEvent', () => {
  it('maps every event the backend sends', () => {
    const source = {
      organization: 'openmfp',
      repository: 'portal-ui-lib',
      source_path: 'README',
      chunk_index: 10,
      heading: 'openmfp/portal-ui-lib > Portal UI Library > Requirements',
      distance: 0.305,
    }

    expect(toAskEvent({ event: 'sources', data: JSON.stringify([source]) })).toEqual({
      type: 'sources',
      sources: [source],
    })
    expect(
      toAskEvent({
        event: 'tool_call',
        data: '{"name": "search_docs", "input": {"query": "build"}}',
      }),
    ).toEqual({ type: 'tool_call', name: 'search_docs', input: { query: 'build' } })
    expect(toAskEvent({ event: 'delta', data: '{"text": "npm i"}' })).toEqual({
      type: 'delta',
      text: 'npm i',
    })
    expect(toAskEvent({ event: 'done', data: '{}' })).toEqual({ type: 'done' })
    expect(toAskEvent({ event: 'error', data: '{"detail": "The Claude API request failed"}' })).toEqual({
      type: 'error',
      detail: 'The Claude API request failed',
    })
  })

  it('ignores unknown events', () => {
    expect(toAskEvent({ event: 'ping', data: '{}' })).toBeUndefined()
  })
})
