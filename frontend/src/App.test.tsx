import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import App from './App'

describe('App', () => {
  it('shows the page title in the full-page layout', () => {
    const html = renderToStaticMarkup(<App />)

    expect(html).toContain('Platform Mesh Copilot')
    expect(html).toContain('<header')
    expect(html).toContain('rows="3"')
    expect(html).not.toContain('text-sm">Ask</button>')
  })

  it('leaves out the title and uses a smaller input when embedded', () => {
    const html = renderToStaticMarkup(<App embedded />)

    expect(html).not.toContain('Platform Mesh Copilot')
    expect(html).toContain('rows="2"')
    expect(html).toContain('Try one of these')
    expect(html).toContain('px-3 py-2 text-sm">Ask</button>')
  })

  it('shows the text size buttons only when embedded', () => {
    expect(renderToStaticMarkup(<App />)).not.toContain('Larger text')

    const html = renderToStaticMarkup(<App embedded />)
    expect(html).toContain('aria-label="Smaller text"')
    expect(html).toContain('aria-label="Larger text"')
  })
})
