import { isPortalOrigin } from './origins'

export const PORTAL_MESSAGE = {
  context: 'pm-copilot.context',
  ready: 'pm-copilot.ready',
  contentChanged: 'pm-copilot.content-changed',
} as const

export interface PortalAccount {
  kcpPath?: string
  accountPath?: string
  entityName?: string
}

export interface PortalContext {
  token: string | null
  account: PortalAccount
}

export interface PortalMessageEvent {
  data: unknown
  origin: string
  source: unknown
}

export function readPortalContext(
  event: PortalMessageEvent,
  parent: unknown,
  allowedOrigins: readonly string[],
): PortalContext | undefined {
  if (event.source !== parent || !isPortalOrigin(event.origin, allowedOrigins)) {
    return undefined
  }
  if (!isRecord(event.data) || event.data.type !== PORTAL_MESSAGE.context) {
    return undefined
  }
  const { token, account } = event.data
  return {
    token: typeof token === 'string' && token !== '' ? token : null,
    account: isRecord(account) ? portalAccount(account) : {},
  }
}

export function portalOrigin(
  ancestorOrigins: readonly string[],
  referrer: string,
  allowedOrigins: readonly string[],
): string | undefined {
  const candidate = ancestorOrigins[0] ?? originOf(referrer)
  return candidate !== undefined && isPortalOrigin(candidate, allowedOrigins) ? candidate : undefined
}

function portalAccount(account: Record<string, unknown>): PortalAccount {
  const result: PortalAccount = {}
  for (const key of ['kcpPath', 'accountPath', 'entityName'] as const) {
    const value = account[key]
    if (typeof value === 'string' && value !== '') {
      result[key] = value
    }
  }
  return result
}

function originOf(url: string): string | undefined {
  try {
    return new URL(url).origin
  } catch {
    return undefined
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null
}
