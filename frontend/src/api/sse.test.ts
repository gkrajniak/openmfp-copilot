import { describe, expect, it } from 'vitest'
import { parseSseBlock, readSse, type SseMessage } from './sse'

function streamOf(...chunks: string[]): ReadableStream<Uint8Array> {
  const encoder = new TextEncoder()
  return new ReadableStream({
    start(controller) {
      for (const chunk of chunks) {
        controller.enqueue(encoder.encode(chunk))
      }
      controller.close()
    },
  })
}

async function collect(body: ReadableStream<Uint8Array>): Promise<SseMessage[]> {
  const messages: SseMessage[] = []
  for await (const message of readSse(body)) {
    messages.push(message)
  }
  return messages
}

describe('parseSseBlock', () => {
  it('reads the event name and data', () => {
    expect(parseSseBlock('event: delta\ndata: {"text": "Hi"}')).toEqual({
      event: 'delta',
      data: '{"text": "Hi"}',
    })
  })

  it('defaults the event name to message and joins multi-line data', () => {
    expect(parseSseBlock('data: first\ndata: second')).toEqual({
      event: 'message',
      data: 'first\nsecond',
    })
  })

  it('ignores comments and blocks without data', () => {
    expect(parseSseBlock(': ping')).toBeUndefined()
    expect(parseSseBlock('event: done')).toBeUndefined()
  })
})

describe('readSse', () => {
  it('yields messages split across chunks with CRLF line endings', async () => {
    const body = streamOf(
      'event: sources\r\ndata: []\r\n\r',
      '\nevent: del',
      'ta\r\ndata: {"text":"Hello"}\r\n\r\nevent: done\r\ndata: {}\r\n\r\n',
    )

    expect(await collect(body)).toEqual([
      { event: 'sources', data: '[]' },
      { event: 'delta', data: '{"text":"Hello"}' },
      { event: 'done', data: '{}' },
    ])
  })

  it('decodes multi-byte characters split across chunks', async () => {
    const bytes = new TextEncoder().encode('event: delta\ndata: {"text":"Kraków ›"}\n\n')
    const middleOfLetter = bytes.indexOf(0xc3) + 1
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(bytes.slice(0, middleOfLetter))
        controller.enqueue(bytes.slice(middleOfLetter))
        controller.close()
      },
    })

    expect(await collect(body)).toEqual([{ event: 'delta', data: '{"text":"Kraków ›"}' }])
  })

  it('yields a final message that has no trailing blank line', async () => {
    expect(await collect(streamOf('event: done\ndata: {}'))).toEqual([
      { event: 'done', data: '{}' },
    ])
  })
})
