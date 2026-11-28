export interface SseMessage {
  event: string
  data: string
}

const MESSAGE_SEPARATOR = /\r?\n\r?\n/
const LINE_SEPARATOR = /\r?\n/

export function parseSseBlock(block: string): SseMessage | undefined {
  let event = 'message'
  const data: string[] = []
  for (const line of block.split(LINE_SEPARATOR)) {
    if (line === '' || line.startsWith(':')) {
      continue
    }
    const colon = line.indexOf(':')
    const field = colon === -1 ? line : line.slice(0, colon)
    const raw = colon === -1 ? '' : line.slice(colon + 1)
    const value = raw.startsWith(' ') ? raw.slice(1) : raw
    if (field === 'event') {
      event = value
    } else if (field === 'data') {
      data.push(value)
    }
  }
  return data.length > 0 ? { event, data: data.join('\n') } : undefined
}

export async function* readSse(body: ReadableStream<Uint8Array>): AsyncGenerator<SseMessage> {
  const reader = body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  try {
    for (;;) {
      const { value, done } = await reader.read()
      if (done) {
        break
      }
      buffer += decoder.decode(value, { stream: true })
      const blocks = buffer.split(MESSAGE_SEPARATOR)
      buffer = blocks.pop() ?? ''
      for (const block of blocks) {
        const message = parseSseBlock(block)
        if (message) {
          yield message
        }
      }
    }
    const last = parseSseBlock(buffer + decoder.decode())
    if (last) {
      yield last
    }
  } finally {
    reader.releaseLock()
  }
}
