import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'

interface AnswerTextProps {
  markdown: string
}

export function AnswerText({ markdown }: AnswerTextProps) {
  return (
    <article className="prose prose-slate max-w-none rounded-lg bg-slate-50 p-4">
      <Markdown remarkPlugins={[remarkGfm]}>{markdown}</Markdown>
    </article>
  )
}
