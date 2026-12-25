import { describe, expect, it } from 'vitest'
import { PORTAL_MESSAGE, portalOrigin, readPortalContext } from './messages'

const parent = {}
const allowed = ['http://*.portal.localhost:4300']
const origin = 'http://sub.portal.localhost:4300'
const data = {
  type: PORTAL_MESSAGE.context,
  sequence: 1,
  token: 'id-token',
  account: { kcpPath: 'root:orgs:sub:a1', accountPath: 'a1', entityName: 'core_platform-mesh_io_account' },
  kcpWorkspaceUrl: 'https://kcp.example/clusters/root:orgs:sub:a1',
  crdGatewayApiUrl: 'https://gateway.example/graphql',
}

describe('readPortalContext', () => {
  it('keeps the token and the account from the portal', () => {
    expect(readPortalContext({ data, origin, source: parent }, parent, allowed)).toEqual({
      token: 'id-token',
      account: { kcpPath: 'root:orgs:sub:a1', accountPath: 'a1', entityName: 'core_platform-mesh_io_account' },
    })
  })

  it('ignores a message from another origin', () => {
    expect(readPortalContext({ data, origin: 'https://attacker.example', source: parent }, parent, allowed)).toBeUndefined()
  })

  it('ignores a message from another window', () => {
    expect(readPortalContext({ data, origin, source: {} }, parent, allowed)).toBeUndefined()
  })

  it('ignores other message types', () => {
    const other = { ...data, type: 'portal.provider-panel.context' }
    expect(readPortalContext({ data: other, origin, source: parent }, parent, allowed)).toBeUndefined()
    expect(readPortalContext({ data: 'text', origin, source: parent }, parent, allowed)).toBeUndefined()
  })

  it('treats a missing token as signed out and drops invalid account fields', () => {
    const signedOut = { type: PORTAL_MESSAGE.context, token: null, account: { kcpPath: 7, accountPath: '' } }
    expect(readPortalContext({ data: signedOut, origin, source: parent }, parent, allowed)).toEqual({
      token: null,
      account: {},
    })
  })
})

describe('portalOrigin', () => {
  it('prefers the ancestor origin', () => {
    expect(portalOrigin([origin], 'https://attacker.example/', allowed)).toBe(origin)
  })

  it('falls back to the referrer', () => {
    expect(portalOrigin([], `${origin}/home/accounts/a1/dashboard`, allowed)).toBe(origin)
  })

  it('is undefined when the embedding page is not a portal', () => {
    expect(portalOrigin(['https://attacker.example'], '', allowed)).toBeUndefined()
    expect(portalOrigin([], '', allowed)).toBeUndefined()
  })
})
