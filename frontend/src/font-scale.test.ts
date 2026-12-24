import { describe, expect, it } from 'vitest'
import {
  DEFAULT_FONT_SCALE,
  FONT_SCALES,
  isLargestFontScale,
  isSmallestFontScale,
  readFontScale,
  stepFontScale,
} from './font-scale'

describe('readFontScale', () => {
  it('uses a stored scale from the list', () => {
    expect(readFontScale('1.25')).toBe(1.25)
  })

  it('falls back to the default for a missing or unknown value', () => {
    expect(readFontScale(null)).toBe(DEFAULT_FONT_SCALE)
    expect(readFontScale('3')).toBe(DEFAULT_FONT_SCALE)
    expect(readFontScale('large')).toBe(DEFAULT_FONT_SCALE)
  })
})

describe('stepFontScale', () => {
  it('moves one step up and down', () => {
    expect(stepFontScale(1, 1)).toBe(1.125)
    expect(stepFontScale(1, -1)).toBe(0.875)
  })

  it('stays at the ends of the list', () => {
    expect(stepFontScale(FONT_SCALES[0], -1)).toBe(FONT_SCALES[0])
    expect(stepFontScale(FONT_SCALES[FONT_SCALES.length - 1], 1)).toBe(
      FONT_SCALES[FONT_SCALES.length - 1],
    )
  })
})

describe('font scale ends', () => {
  it('knows the smallest and the largest scale', () => {
    expect(isSmallestFontScale(FONT_SCALES[0])).toBe(true)
    expect(isLargestFontScale(FONT_SCALES[FONT_SCALES.length - 1])).toBe(true)
    expect(isSmallestFontScale(DEFAULT_FONT_SCALE)).toBe(false)
    expect(isLargestFontScale(DEFAULT_FONT_SCALE)).toBe(false)
  })
})
