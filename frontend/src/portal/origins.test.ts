import { describe, expect, it } from 'vitest'
import { DEFAULT_PORTAL_ORIGINS, isPortalOrigin, parsePortalOrigins } from './origins'

describe('parsePortalOrigins', () => {
  it('uses the local portal origins when the variable is not set', () => {
    expect(parsePortalOrigins(undefined)).toEqual(DEFAULT_PORTAL_ORIGINS)
    expect(parsePortalOrigins('  ')).toEqual(DEFAULT_PORTAL_ORIGINS)
  })

  it('splits, trims and normalizes the list', () => {
    expect(parsePortalOrigins(' https://Portal.example.com/ , https://*.portal.example.com,')).toEqual([
      'https://portal.example.com',
      'https://*.portal.example.com',
    ])
  })
})

describe('isPortalOrigin', () => {
  it('accepts the default portal origins of every organization', () => {
    for (const origin of [
      'http://portal.localhost:4300',
      'http://sub.portal.localhost:4300',
      'https://pm.127-0-0-1.sslip.io:31000',
      'https://sub.pm.127-0-0-1.sslip.io:31000',
    ]) {
      expect(isPortalOrigin(origin, DEFAULT_PORTAL_ORIGINS)).toBe(true)
    }
  })

  it('accepts an exact origin only as written', () => {
    const allowed = ['https://portal.example.com']
    expect(isPortalOrigin('https://portal.example.com', allowed)).toBe(true)
    expect(isPortalOrigin('http://portal.example.com', allowed)).toBe(false)
    expect(isPortalOrigin('https://portal.example.com:8443', allowed)).toBe(false)
    expect(isPortalOrigin('https://sub.portal.example.com', allowed)).toBe(false)
  })

  it('lets a wildcard match exactly one subdomain label', () => {
    const allowed = ['https://*.portal.example.com']
    expect(isPortalOrigin('https://sub.portal.example.com', allowed)).toBe(true)
    expect(isPortalOrigin('https://a.b.portal.example.com', allowed)).toBe(false)
    expect(isPortalOrigin('https://portal.example.com', allowed)).toBe(false)
    expect(isPortalOrigin('https://evilportal.example.com', allowed)).toBe(false)
  })

  it('keeps the scheme and port of a wildcard', () => {
    const allowed = ['https://*.portal.example.com:31000']
    expect(isPortalOrigin('http://sub.portal.example.com:31000', allowed)).toBe(false)
    expect(isPortalOrigin('https://sub.portal.example.com', allowed)).toBe(false)
  })

  it('rejects other sites', () => {
    expect(isPortalOrigin('https://attacker.example', DEFAULT_PORTAL_ORIGINS)).toBe(false)
    expect(isPortalOrigin('null', DEFAULT_PORTAL_ORIGINS)).toBe(false)
  })
})
