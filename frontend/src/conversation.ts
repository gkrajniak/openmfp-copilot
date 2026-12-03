import type { Exchange } from './api/ask'
import { type AnswerAction, type AnswerState, answerReducer, initialAnswer } from './answer'

export interface Turn {
  id: number
  question: string
  answer: AnswerState
}

export interface ConversationState {
  turns: Turn[]
}

export type ConversationAction =
  | { type: 'ask'; turnId: number; question: string }
  | { type: 'answer'; turnId: number; action: AnswerAction }
  | { type: 'reset' }

export const initialConversation: ConversationState = { turns: [] }

export function conversationReducer(
  state: ConversationState,
  action: ConversationAction,
): ConversationState {
  switch (action.type) {
    case 'ask':
      return {
        turns: [
          ...state.turns,
          {
            id: action.turnId,
            question: action.question,
            answer: answerReducer(initialAnswer, { type: 'start' }),
          },
        ],
      }
    case 'answer':
      return {
        turns: state.turns.map((turn) =>
          turn.id === action.turnId
            ? { ...turn, answer: answerReducer(turn.answer, action.action) }
            : turn,
        ),
      }
    case 'reset':
      return initialConversation
  }
}

export function isStreaming(state: ConversationState): boolean {
  return state.turns.some((turn) => turn.answer.status === 'streaming')
}

export function historyOf(turns: Turn[]): Exchange[] {
  return turns
    .filter(
      (turn) =>
        (turn.answer.status === 'done' || turn.answer.status === 'stopped') &&
        turn.answer.text.trim() !== '',
    )
    .map((turn) => ({ question: turn.question, answer: turn.answer.text }))
}
