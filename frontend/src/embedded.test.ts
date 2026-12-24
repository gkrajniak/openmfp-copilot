import { describe, expect, it } from 'vitest'
import { isEmbedded } from './embedded'

describe('isEmbedded', () => {
  it('is true for embedded=1', () => {
    expect(isEmbedded('?embedded=1')).toBe(true)
  })

  it('is true when other parameters come first', () => {
    expect(isEmbedded('?apiBaseUrl=http%3A%2F%2Flocalhost%3A8000&embedded=1')).toBe(true)
  })

  it('is false without the parameter', () => {
    expect(isEmbedded('')).toBe(false)
  })

  it('is false for any other value', () => {
    expect(isEmbedded('?embedded=true')).toBe(false)
    expect(isEmbedded('?embedded=0')).toBe(false)
  })
})
