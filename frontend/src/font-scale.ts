export const FONT_SCALES = [0.875, 1, 1.125, 1.25, 1.5] as const

export const DEFAULT_FONT_SCALE = 1

export const FONT_SCALE_KEY = 'pm-copilot.font-scale'

export function readFontScale(stored: string | null): number {
  const scale = Number(stored)
  return FONT_SCALES.some((option) => option === scale) ? scale : DEFAULT_FONT_SCALE
}

export function stepFontScale(current: number, direction: 1 | -1): number {
  const index = FONT_SCALES.findIndex((option) => option === current)
  const next = FONT_SCALES[(index === -1 ? FONT_SCALES.indexOf(DEFAULT_FONT_SCALE) : index) + direction]
  return next ?? current
}

export function isSmallestFontScale(scale: number): boolean {
  return scale === FONT_SCALES[0]
}

export function isLargestFontScale(scale: number): boolean {
  return scale === FONT_SCALES[FONT_SCALES.length - 1]
}
