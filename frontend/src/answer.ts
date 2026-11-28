import type { AskEvent, Source } from './api/ask'

export interface ToolCallStatus {
  name: string
  input: Record<string, unknown>
}

export interface AnswerState {
  status: 'idle' | 'streaming' | 'done' | 'error'
  text: string
  sources: Source[]
  toolCalls: ToolCallStatus[]
  error: string | null
}

export type AnswerAction = AskEvent | { type: 'start' } | { type: 'failed'; detail: string }

export const initialAnswer: AnswerState = {
  status: 'idle',
  text: '',
  sources: [],
  toolCalls: [],
  error: null,
}

export function answerReducer(state: AnswerState, action: AnswerAction): AnswerState {
  switch (action.type) {
    case 'start':
      return { ...initialAnswer, status: 'streaming' }
    case 'sources':
      return { ...state, sources: action.sources }
    case 'tool_call':
      return { ...state, toolCalls: [...state.toolCalls, { name: action.name, input: action.input }] }
    case 'delta':
      return { ...state, text: state.text + action.text }
    case 'done':
      return { ...state, status: 'done' }
    case 'error':
    case 'failed':
      return { ...state, status: 'error', error: action.detail }
  }
}

export function shortHeading(source: Source): string {
  const prefix = `${source.organization}/${source.repository} > `
  return source.heading.startsWith(prefix) ? source.heading.slice(prefix.length) : source.heading
}
