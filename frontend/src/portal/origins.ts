export const DEFAULT_PORTAL_ORIGINS = [
  'http://portal.localhost:4300',
  'http://*.portal.localhost:4300',
  'https://pm.127-0-0-1.sslip.io:31000',
  'https://*.pm.127-0-0-1.sslip.io:31000',
]

const WILDCARD_LABEL = '*.'
const SUBDOMAIN_LABEL = /^[a-z0-9]([a-z0-9-]*[a-z0-9])?$/

export function parsePortalOrigins(value: string | undefined): string[] {
  if (value === undefined || value.trim() === '') {
    return DEFAULT_PORTAL_ORIGINS
  }
  return value
    .split(',')
    .map((origin) => origin.trim().toLowerCase().replace(/\/+$/, ''))
    .filter((origin) => origin !== '')
}

export function isPortalOrigin(origin: string, allowed: readonly string[]): boolean {
  return allowed.some((pattern) => matchesOrigin(origin, pattern))
}

function matchesOrigin(origin: string, pattern: string): boolean {
  const schemeEnd = pattern.indexOf('://') + 3
  if (schemeEnd < 3 || !pattern.startsWith(WILDCARD_LABEL, schemeEnd)) {
    return origin === pattern
  }
  const scheme = pattern.slice(0, schemeEnd)
  const suffix = pattern.slice(schemeEnd + 1)
  if (!origin.startsWith(scheme) || !origin.endsWith(suffix)) {
    return false
  }
  const label = origin.slice(scheme.length, origin.length - suffix.length)
  return SUBDOMAIN_LABEL.test(label)
}

export const PORTAL_ORIGINS: string[] = parsePortalOrigins(import.meta.env.VITE_PORTAL_ORIGINS)
