import { afterEach, describe, expect, it, vi } from 'vitest'
import { askStream, toAskEvent } from './ask'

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

describe('askStream', () => {
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('posts the question with the earlier exchanges and yields the events', async () => {
    const fetchMock = vi.fn(
      async (_url: string, _init: RequestInit) =>
        new Response('event: delta\ndata: {"text": "Set the theme."}\n\nevent: done\ndata: {}\n\n'),
    )
    vi.stubGlobal('fetch', fetchMock)
    const history = [{ question: 'What is portal-ui-lib?', answer: 'It builds portals.' }]

    const events = []
    for await (const event of askStream('How do I configure it?', history)) {
      events.push(event)
    }

    expect(events).toEqual([{ type: 'delta', text: 'Set the theme.' }, { type: 'done' }])
    const [url, init] = fetchMock.mock.calls[0]
    expect(url).toBe('http://localhost:8000/ask/stream')
    expect(JSON.parse(init.body as string)).toEqual({ question: 'How do I configure it?', history })
  })
})
