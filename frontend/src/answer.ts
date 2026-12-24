import type { AskEvent, Source } from './api/ask'

export interface ToolCallStatus {
  name: string
  input: Record<string, unknown>
}

export interface AnswerState {
  status: 'idle' | 'streaming' | 'done' | 'stopped' | 'error'
  text: string
  sources: Source[]
  toolCalls: ToolCallStatus[]
  error: string | null
  threadId: string | null
}

export type AnswerAction =
  | AskEvent
  | { type: 'start' }
  | { type: 'stopped' }
  | { type: 'ended' }
  | { type: 'failed'; detail: string }

export const ENDED_EARLY_DETAIL = 'The answer ended before it was finished.'

export const initialAnswer: AnswerState = {
  status: 'idle',
  text: '',
  sources: [],
  toolCalls: [],
  error: null,
  threadId: null,
}

export function answerReducer(state: AnswerState, action: AnswerAction): AnswerState {
  switch (action.type) {
    case 'start':
      return { ...initialAnswer, status: 'streaming' }
    case 'thread':
      return { ...state, threadId: action.threadId }
    case 'sources':
      return { ...state, sources: action.sources }
    case 'tool_call':
      return { ...state, toolCalls: [...state.toolCalls, { name: action.name, input: action.input }] }
    case 'delta':
      return { ...state, text: state.text + action.text }
    case 'done':
      return { ...state, status: 'done' }
    case 'stopped':
      return state.status === 'streaming' ? { ...state, status: 'stopped' } : state
    case 'ended':
      return state.status === 'streaming'
        ? { ...state, status: 'error', error: ENDED_EARLY_DETAIL }
        : state
    case 'error':
    case 'failed':
      return { ...state, status: 'error', error: action.detail }
  }
}

export function sourceKey(source: Source): string {
  return `${source.organization}/${source.repository}/${source.source_path}/${source.chunk_index}`
}

export function shortHeading(source: Source): string {
  const prefix = `${source.organization}/${source.repository} > `
  return source.heading.startsWith(prefix) ? source.heading.slice(prefix.length) : source.heading
}

export const EXAMPLE_QUESTIONS = [
  'How do I build both server libraries?',
  'Which environment variables configure authentication for the portal server?',
  'How do I add openmfp/portal-ui-lib to an Angular app?',
  'What is the generic UI feature of the Platform Mesh portal-ui-lib?',
]

function text(value: unknown): string {
  return typeof value === 'string' ? value : JSON.stringify(value)
}

export function describeToolCall(call: ToolCallStatus): string {
  switch (call.name) {
    case 'search_docs':
      return `Searching the docs for “${text(call.input.query)}”`
    case 'get_readme':
      return `Reading the README of ${text(call.input.organization)}/${text(call.input.name)}`
    case 'get_document':
      return `Reading ${text(call.input.path)} of ${text(call.input.organization)}/${text(call.input.name)}`
    default:
      return `Calling ${call.name}`
  }
}
