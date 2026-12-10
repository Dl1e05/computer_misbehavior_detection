import { parseFrame, type RealtimeMessage } from './protocol'

export type ConnectionState = 'connecting' | 'live' | 'reconnecting' | 'offline'

export interface RealtimeClientOptions {
  url: string
  onMessage: (message: RealtimeMessage) => void
  // Messages may have been missed (every ready, resync, sequence gap): the owner refetches its data
  onSync: () => void
  // Resolves to true when the login behind the token is still valid, so reconnecting makes sense
  onUnauthorized: (token: string) => Promise<boolean>
}

export interface RealtimeClient {
  start: (token: string) => void
  stop: () => void
  getState: () => ConnectionState
  subscribe: (listener: () => void) => () => void
}

const CLOSE_UNAUTHENTICATED = 4401
const BACKOFF_BASE_MS = 1000
const BACKOFF_MAX_MS = 30_000
const READY_TIMEOUT_MS = 15_000
// The server pings every 30 s, so a longer silence means a half-open socket nobody told us about
const SILENCE_TIMEOUT_MS = 75_000
// A connection that dies sooner does not reset the backoff, or a broken server would be hammered
const STABLE_AFTER_MS = 10_000
const SEEN_LIMIT = 500

// Equal jitter: half of the delay is fixed, half is random, so reconnecting clients spread out
function retryDelay(attempt: number): number {
  const ceiling = Math.min(BACKOFF_BASE_MS * 2 ** attempt, BACKOFF_MAX_MS)
  return ceiling / 2 + Math.random() * (ceiling / 2)
}

export function createRealtimeClient(options: RealtimeClientOptions): RealtimeClient {
  const listeners = new Set<() => void>()
  const seen = new Set<string>()
  let state: ConnectionState = 'offline'
  let token: string | null = null
  let socket: WebSocket | null = null
  let ready = false
  // Until the first ready or failure the state is "connecting", afterwards "reconnecting"
  let retrying = false
  let attempt = 0
  let lastSequence = 0
  // Bumped on stop and restart, so a late auth check cannot revive an abandoned connection
  let generation = 0
  let retryTimer: ReturnType<typeof setTimeout> | undefined
  let watchdog: ReturnType<typeof setTimeout> | undefined
  let stableTimer: ReturnType<typeof setTimeout> | undefined

  function setState(next: ConnectionState) {
    if (next === state) return
    state = next
    listeners.forEach((listener) => listener())
  }

  function detach() {
    clearTimeout(watchdog)
    clearTimeout(stableTimer)
    ready = false
    const current = socket
    socket = null
    if (!current) return
    current.onopen = null
    current.onmessage = null
    current.onerror = null
    current.onclose = null
    current.close()
  }

  function armWatchdog(ms: number) {
    clearTimeout(watchdog)
    watchdog = setTimeout(() => lose(null), ms)
  }

  function scheduleRetry() {
    if (!navigator.onLine) {
      setState('offline')
      return
    }
    setState('reconnecting')
    clearTimeout(retryTimer)
    retryTimer = setTimeout(connect, retryDelay(attempt))
    attempt += 1
  }

  async function recheckAuth(expectedToken: string) {
    setState('reconnecting')
    const current = generation
    const valid = await options.onUnauthorized(expectedToken).catch(() => true)
    if (valid && current === generation) scheduleRetry()
  }

  function lose(code: number | null) {
    const expectedToken = token
    detach()
    if (expectedToken === null) return
    retrying = true
    if (code === CLOSE_UNAUTHENTICATED) void recheckAuth(expectedToken)
    else scheduleRetry()
  }

  function isDuplicate(messageId: string): boolean {
    if (seen.has(messageId)) return true
    seen.add(messageId)
    if (seen.size > SEEN_LIMIT) {
      const oldest = seen.values().next().value
      if (oldest !== undefined) seen.delete(oldest)
    }
    return false
  }

  function handleReady() {
    ready = true
    retrying = true
    lastSequence = 0
    setState('live')
    armWatchdog(SILENCE_TIMEOUT_MS)
    clearTimeout(stableTimer)
    stableTimer = setTimeout(() => {
      attempt = 0
    }, STABLE_AFTER_MS)
    options.onSync()
  }

  function handleData(data: unknown) {
    const frame = parseFrame(data)
    if (frame === null) return
    if (frame.kind === 'ready') {
      handleReady()
      return
    }
    if (!ready) return

    armWatchdog(SILENCE_TIMEOUT_MS)
    if (frame.kind === 'ping') {
      if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ type: 'pong' }))
      return
    }

    const gap = frame.sequence !== lastSequence + 1
    lastSequence = frame.sequence
    if (gap || frame.kind === 'resync') options.onSync()
    if (frame.kind === 'message' && frame.message && !isDuplicate(frame.message.messageId)) {
      options.onMessage(frame.message)
    }
  }

  function connect() {
    if (token === null) return
    detach()
    if (!navigator.onLine) {
      setState('offline')
      return
    }

    setState(retrying ? 'reconnecting' : 'connecting')
    const authToken = token
    let next: WebSocket
    try {
      next = new WebSocket(options.url)
    } catch {
      lose(null)
      return
    }
    socket = next
    next.onopen = () => next.send(JSON.stringify({ type: 'auth', token: authToken }))
    next.onmessage = (event) => handleData(event.data)
    next.onclose = (event) => lose(event.code)
    armWatchdog(READY_TIMEOUT_MS)
  }

  function handleOnline() {
    // A socket that exists is either being opened or healthy, only a waiting client needs a push
    if (token === null || socket !== null) return
    generation += 1
    clearTimeout(retryTimer)
    attempt = 0
    connect()
  }

  function handleOffline() {
    if (token === null) return
    generation += 1
    clearTimeout(retryTimer)
    detach()
    setState('offline')
  }

  function stop() {
    generation += 1
    token = null
    clearTimeout(retryTimer)
    detach()
    seen.clear()
    window.removeEventListener('online', handleOnline)
    window.removeEventListener('offline', handleOffline)
    setState('offline')
  }

  return {
    start(newToken) {
      stop()
      token = newToken
      retrying = false
      attempt = 0
      window.addEventListener('online', handleOnline)
      window.addEventListener('offline', handleOffline)
      connect()
    },
    stop,
    getState: () => state,
    subscribe(listener) {
      listeners.add(listener)
      return () => listeners.delete(listener)
    },
  }
}
