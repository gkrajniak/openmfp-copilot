export const API_BASE_URL_PARAM = 'apiBaseUrl'

export const DEFAULT_API_BASE_URL = 'http://localhost:8000'

export function resolveApiBaseUrl(search: string, fallback: string): string {
  const requested = new URLSearchParams(search).get(API_BASE_URL_PARAM)
  if (!requested) {
    return fallback
  }
  let url: URL
  try {
    url = new URL(requested)
  } catch {
    return fallback
  }
  if (url.protocol !== 'http:' && url.protocol !== 'https:') {
    return fallback
  }
  return `${url.origin}${url.pathname}`.replace(/\/+$/, '')
}
