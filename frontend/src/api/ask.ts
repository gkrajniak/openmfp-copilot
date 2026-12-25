import { DEFAULT_API_BASE_URL, resolveApiBaseUrl } from './base-url'
import type { PortalContext } from '../portal/messages'
import { readSse, type SseMessage } from './sse'

export interface Source {
  organization: string
  repository: string
  source_path: string
  chunk_index: number
  heading: string
  distance: number
}

export type AskEvent =
  | { type: 'thread'; threadId: string }
  | { type: 'sources'; sources: Source[] }
  | { type: 'tool_call'; name: string; input: Record<string, unknown> }
  | { type: 'delta'; text: string }
  | { type: 'done' }
  | { type: 'error'; detail: string }

export const API_BASE_URL: string = resolveApiBaseUrl(
  globalThis.location?.search ?? '',
  import.meta.env.VITE_API_BASE_URL ?? DEFAULT_API_BASE_URL,
)

export class AskRequestError extends Error {
  readonly status: number

  constructor(status: number) {
    super(`The backend answered with status ${status}`)
    this.status = status
  }
}

export function toAskEvent(message: SseMessage): AskEvent | undefined {
  const data: unknown = JSON.parse(message.data)
  switch (message.event) {
    case 'thread':
      return { type: 'thread', threadId: (data as { thread_id: string }).thread_id }
    case 'sources':
      return { type: 'sources', sources: data as Source[] }
    case 'tool_call': {
      const call = data as { name: string; input: Record<string, unknown> }
      return { type: 'tool_call', name: call.name, input: call.input }
    }
    case 'delta':
      return { type: 'delta', text: (data as { text: string }).text }
    case 'done':
      return { type: 'done' }
    case 'error':
      return { type: 'error', detail: (data as { detail: string }).detail }
    default:
      return undefined
  }
}

export const KCP_PATH_HEADER = 'X-PM-Kcp-Path'

export function portalHeaders(portal: PortalContext | null): Record<string, string> {
  const headers: Record<string, string> = {}
  if (portal?.token) {
    headers.Authorization = `Bearer ${portal.token}`
  }
  if (portal?.account.kcpPath) {
    headers[KCP_PATH_HEADER] = portal.account.kcpPath
  }
  return headers
}

export async function* askStream(
  question: string,
  threadId: string | null,
  model: string | null = null,
  signal?: AbortSignal,
  portal: PortalContext | null = null,
): AsyncGenerator<AskEvent> {
  const response = await fetch(`${API_BASE_URL}/agent/ask/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream', ...portalHeaders(portal) },
    body: JSON.stringify({ question, thread_id: threadId, model }),
    signal,
  })
  if (!response.ok || !response.body) {
    throw new AskRequestError(response.status)
  }
  for await (const message of readSse(response.body)) {
    const event = toAskEvent(message)
    if (event) {
      yield event
    }
  }
}
