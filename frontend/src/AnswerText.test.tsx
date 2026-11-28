import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import { AnswerText } from './AnswerText'

function render(markdown: string): string {
  return renderToStaticMarkup(<AnswerText markdown={markdown} />)
}

describe('AnswerText', () => {
  it('renders headings, lists and code blocks', () => {
    const html = render('## Build\n\n- install\n- build\n\n```bash\nnpm run build\n```')

    expect(html).toContain('<h2>Build</h2>')
    expect(html).toContain('<li>install</li>')
    expect(html).toContain('<code class="language-bash">npm run build\n</code>')
  })

  it('renders GitHub-flavoured tables', () => {
    const html = render('| Property | Description |\n|---|---|\n| IDP_NAMES | Identity providers |')

    expect(html).toContain('<table>')
    expect(html).toContain('<td>IDP_NAMES</td>')
  })

  it('shows raw HTML from the answer as text instead of rendering it', () => {
    const html = render('<img src=x onerror="alert(1)">')

    expect(html).not.toContain('<img')
    expect(html).toContain('&lt;img src=x onerror=&quot;alert(1)&quot;&gt;')
  })

  it('renders half-finished markdown while the answer is still streaming', () => {
    const html = render('Use this:\n\n```bash\nnpm ins')

    expect(html).toContain('<code class="language-bash">npm ins')
  })
})
