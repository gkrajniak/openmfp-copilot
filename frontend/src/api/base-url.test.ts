import { describe, expect, it } from 'vitest'
import { resolveApiBaseUrl } from './base-url'

const FALLBACK = 'http://localhost:8000'

describe('resolveApiBaseUrl', () => {
  it('uses the fallback without the parameter', () => {
    expect(resolveApiBaseUrl('', FALLBACK)).toBe(FALLBACK)
    expect(resolveApiBaseUrl('?embedded=1', FALLBACK)).toBe(FALLBACK)
  })

  it('uses the apiBaseUrl parameter', () => {
    expect(resolveApiBaseUrl('?embedded=1&apiBaseUrl=https%3A%2F%2Fcopilot.example.com', FALLBACK)).toBe(
      'https://copilot.example.com',
    )
  })

  it('keeps a path prefix and drops trailing slashes', () => {
    expect(resolveApiBaseUrl('?apiBaseUrl=http://localhost:9000/copilot/', FALLBACK)).toBe(
      'http://localhost:9000/copilot',
    )
  })

  it('drops a query string and fragment from the parameter', () => {
    expect(resolveApiBaseUrl('?apiBaseUrl=' + encodeURIComponent('http://localhost:9000/?a=1#b'), FALLBACK)).toBe(
      'http://localhost:9000',
    )
  })

  it('uses the fallback for a value that is not an http or https URL', () => {
    expect(resolveApiBaseUrl('?apiBaseUrl=not-a-url', FALLBACK)).toBe(FALLBACK)
    expect(resolveApiBaseUrl('?apiBaseUrl=javascript:alert(1)', FALLBACK)).toBe(FALLBACK)
    expect(resolveApiBaseUrl('?apiBaseUrl=', FALLBACK)).toBe(FALLBACK)
  })
})
