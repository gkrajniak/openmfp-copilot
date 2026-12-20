import { afterEach, describe, expect, it, vi } from 'vitest'
import { chooseModel, describeModel, fetchModels, type ModelCatalog } from './models'

const CATALOG: ModelCatalog = {
  defaultModel: 'claude-haiku-5-5',
  models: [
    { id: 'claude-haiku-5-5', name: 'Claude Haiku 5.5', inputUsdPerMtok: 0.1, outputUsdPerMtok: 0.5 },
    { id: 'claude-sonnet-5-5', name: 'Claude Sonnet 5.5', inputUsdPerMtok: 2, outputUsdPerMtok: 10 },
  ],
}

describe('fetchModels', () => {
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('reads the allowed models and the default from the backend', async () => {
    const fetchMock = vi.fn(
      async (_url: string, _init: RequestInit) =>
        new Response(
          JSON.stringify({
            default: 'claude-haiku-5-5',
            models: [
              {
                id: 'claude-haiku-5-5',
                name: 'Claude Haiku 5.5',
                input_usd_per_mtok: 0.1,
                output_usd_per_mtok: 0.5,
              },
              {
                id: 'claude-sonnet-5-5',
                name: 'Claude Sonnet 5.5',
                input_usd_per_mtok: 2,
                output_usd_per_mtok: 10,
              },
            ],
          }),
        ),
    )
    vi.stubGlobal('fetch', fetchMock)

    expect(await fetchModels()).toEqual(CATALOG)
    expect(fetchMock.mock.calls[0][0]).toBe('http://localhost:8000/agent/models')
  })

  it('fails when the backend does not answer with the models', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => new Response('', { status: 500 })))

    await expect(fetchModels()).rejects.toThrow('status 500')
  })
})

describe('chooseModel', () => {
  it('keeps the saved model while the backend still allows it', () => {
    expect(chooseModel(CATALOG, 'claude-sonnet-5-5')).toBe('claude-sonnet-5-5')
  })

  it('falls back to the default for a model that is no longer allowed or none saved', () => {
    expect(chooseModel(CATALOG, 'claude-haiku-4-5')).toBe('claude-haiku-5-5')
    expect(chooseModel(CATALOG, null)).toBe('claude-haiku-5-5')
  })
})

describe('describeModel', () => {
  it('shows the name with the input and output price per million tokens', () => {
    expect(describeModel(CATALOG.models[0])).toBe('Claude Haiku 5.5 · $0.10/$0.50 per 1M tokens')
    expect(describeModel(CATALOG.models[1])).toBe('Claude Sonnet 5.5 · $2/$10 per 1M tokens')
  })
})
