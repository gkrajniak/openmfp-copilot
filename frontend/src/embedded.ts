export const EMBEDDED_PARAM = 'embedded'

export function isEmbedded(search: string): boolean {
  return new URLSearchParams(search).get(EMBEDDED_PARAM) === '1'
}
