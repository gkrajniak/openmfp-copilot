import { afterEach, describe, expect, it, vi } from 'vitest'
import { askStream, portalHeaders, toAskEvent } from './ask'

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

    expect(
      toAskEvent({ event: 'thread', data: '{"thread_id": "6f1c2a4e-1d2b-4c3d-9e8f-0a1b2c3d4e5f"}' }),
    ).toEqual({ type: 'thread', threadId: '6f1c2a4e-1d2b-4c3d-9e8f-0a1b2c3d4e5f' })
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

  it('posts the question with the thread to continue and yields the events', async () => {
    const fetchMock = vi.fn(
      async (_url: string, _init: RequestInit) =>
        new Response('event: delta\ndata: {"text": "Set the theme."}\n\nevent: done\ndata: {}\n\n'),
    )
    vi.stubGlobal('fetch', fetchMock)
    const threadId = '6f1c2a4e-1d2b-4c3d-9e8f-0a1b2c3d4e5f'

    const events = []
    for await (const event of askStream('How do I configure it?', threadId)) {
      events.push(event)
    }

    expect(events).toEqual([{ type: 'delta', text: 'Set the theme.' }, { type: 'done' }])
    const [url, init] = fetchMock.mock.calls[0]
    expect(url).toBe('http://localhost:8000/agent/ask/stream')
    expect(JSON.parse(init.body as string)).toEqual({
      question: 'How do I configure it?',
      thread_id: threadId,
      model: null,
    })
  })

  it('starts a new thread when there is none to continue', async () => {
    const fetchMock = vi.fn(
      async (_url: string, _init: RequestInit) => new Response('event: done\ndata: {}\n\n'),
    )
    vi.stubGlobal('fetch', fetchMock)

    const events = []
    for await (const event of askStream('What is portal-ui-lib?', null)) {
      events.push(event)
    }

    expect(events).toEqual([{ type: 'done' }])
    const [, init] = fetchMock.mock.calls[0]
    expect(JSON.parse(init.body as string)).toEqual({
      question: 'What is portal-ui-lib?',
      thread_id: null,
      model: null,
    })
  })

  it('sends the chosen model', async () => {
    const fetchMock = vi.fn(
      async (_url: string, _init: RequestInit) => new Response('event: done\ndata: {}\n\n'),
    )
    vi.stubGlobal('fetch', fetchMock)

    for await (const _event of askStream('What is portal-ui-lib?', null, 'claude-opus-5-5')) {
      continue
    }

    const [, init] = fetchMock.mock.calls[0]
    expect(JSON.parse(init.body as string).model).toBe('claude-opus-5-5')
  })

  it('sends the portal token and workspace with the question', async () => {
    const fetchMock = vi.fn(
      async (_url: string, _init: RequestInit) => new Response('event: done\ndata: {}\n\n'),
    )
    vi.stubGlobal('fetch', fetchMock)
    const portal = { token: 'id-token', account: { kcpPath: 'root:orgs:sub:a1' } }

    for await (const _event of askStream('Add a node', null, null, undefined, portal)) {
      continue
    }

    const [, init] = fetchMock.mock.calls[0]
    expect(init.headers).toMatchObject({ Authorization: 'Bearer id-token', 'X-PM-Kcp-Path': 'root:orgs:sub:a1' })
  })
})

describe('portalHeaders', () => {
  it('sends the portal token and the kcp workspace path', () => {
    expect(
      portalHeaders({ token: 'id-token', account: { kcpPath: 'root:orgs:sub:a1', accountPath: 'a1' } }),
    ).toEqual({ Authorization: 'Bearer id-token', 'X-PM-Kcp-Path': 'root:orgs:sub:a1' })
  })

  it('sends nothing outside the portal or when signed out', () => {
    expect(portalHeaders(null)).toEqual({})
    expect(portalHeaders({ token: null, account: {} })).toEqual({})
  })
})
