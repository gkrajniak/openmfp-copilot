import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import { ConversationTurn } from './ConversationTurn'
import { initialAnswer } from './answer'
import type { Turn } from './conversation'

function render(turn: Turn): string {
  return renderToStaticMarkup(<ConversationTurn turn={turn} />)
}

describe('ConversationTurn', () => {
  it('shows the question and a thinking note before the first text arrives', () => {
    const html = render({
      id: 1,
      question: 'How do I configure it?',
      modelName: null,
      answer: { ...initialAnswer, status: 'streaming' },
    })

    expect(html).toContain('How do I configure it?')
    expect(html).toContain('Thinking…')
    expect(html).not.toContain('Copy answer')
  })

  it('shows a stopped answer with its copy button', () => {
    const html = render({
      id: 1,
      question: 'How do I build it?',
      modelName: null,
      answer: { ...initialAnswer, status: 'stopped', text: 'Run npm' },
    })

    expect(html).toContain('<p>Run npm</p>')
    expect(html).toContain('Stopped')
    expect(html).toContain('Copy answer')
  })

  it('names the model that wrote the answer', () => {
    const html = render({
      id: 1,
      question: 'How do I build it?',
      modelName: 'Claude Opus 5.5',
      answer: { ...initialAnswer, status: 'done', text: 'Run npm' },
    })

    expect(html).toContain('Claude Opus 5.5')
  })
})
