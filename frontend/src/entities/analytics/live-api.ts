import { getSession } from '@/app/session'
import type { AnalyticsState, LiveMessage } from './model'

export class LiveApiError extends Error {
  readonly status: number

  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

async function request(path: string, init: RequestInit = {}): Promise<Response> {
  const token = getSession()?.token
  const response = await fetch(`/live/cameras/${path}`, {
    ...init,
    cache: 'no-store',
    headers: { ...init.headers, ...(token ? { Authorization: `Bearer ${token}` } : {}) },
  })
  if (response.ok) return response

  // No logout on a 401 here: the node checks the token by asking the backend, so its 401 may be the
  // node's own trouble (another backend, a broken link). The panel shows the message; if the token
  // is really invalid, the next backend call ends the session.
  let message = 'Узел аналитики не отвечает'
  try {
    const body = (await response.json()) as { error?: { message?: unknown } }
    if (typeof body.error?.message === 'string') message = body.error.message
  } catch {
    // The gateway answers with an HTML page when the node is down
  }
  throw new LiveApiError(response.status, message)
}

export async function switchModel(code: string, model: string, on: boolean) {
  const response = await request(
    `${encodeURIComponent(code)}/models/${encodeURIComponent(model)}`,
    {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ on }),
    },
  )
  return (await response.json()) as AnalyticsState
}

// Resolves when the node closes the stream, rejects when it breaks
export async function readLiveStream(
  code: string,
  names: boolean,
  signal: AbortSignal,
  onMessage: (message: LiveMessage) => void,
): Promise<void> {
  const response = await request(`${encodeURIComponent(code)}/stream${names ? '?names=1' : ''}`, {
    signal,
  })
  const reader = response.body?.pipeThrough(new TextDecoderStream()).getReader()
  if (!reader) return

  let rest = ''
  for (;;) {
    const { done, value } = await reader.read()
    if (done) return
    const lines = (rest + value).split('\n')
    rest = lines.pop() ?? ''
    for (const line of lines) {
      if (line) onMessage(JSON.parse(line) as LiveMessage)
    }
  }
}
