import { type AnswerAction, type AnswerState, answerReducer, initialAnswer } from './answer'

export interface Turn {
  id: number
  question: string
  modelName: string | null
  answer: AnswerState
}

export interface ConversationState {
  turns: Turn[]
}

export type ConversationAction =
  | { type: 'ask'; turnId: number; question: string; modelName?: string }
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
            modelName: action.modelName ?? null,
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

export function threadOf(turns: Turn[]): string | null {
  const kept = turns.find(
    (turn) =>
      turn.answer.threadId !== null &&
      (turn.answer.status === 'done' ||
        (turn.answer.status === 'stopped' && turn.answer.text.trim() !== '')),
  )
  return kept?.answer.threadId ?? null
}
