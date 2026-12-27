import { createStreamSource } from '@/shared/media/create-stream-source'
import { StreamError, type StreamErrorKind, type StreamSource } from '@/shared/media/stream-source'

export type PlayerErrorReason = Exclude<StreamErrorKind, 'no-source'>

export type PlayerState =
  | { kind: 'disabled' }
  | { kind: 'connecting' }
  | { kind: 'playing'; blocked: boolean }
  | { kind: 'no-source' }
  | { kind: 'reconnecting'; attempt: number }
  | { kind: 'error'; reason: PlayerErrorReason }

export interface Playback {
  retry: () => void
  resume: () => void
  destroy: () => void
}

interface PlaybackOptions {
  code: string
  video: HTMLVideoElement
  delayMs?: number
  onState: (state: PlayerState) => void
}

const NO_SOURCE_RETRY_MS = 10_000
const BACKOFF_BASE_MS = 1000
const BACKOFF_MAX_MS = 30_000
const ATTEMPT_TIMEOUT_MS = 15_000
// With a delay the first frame stands still until the browser's buffer fills up
const BUFFER_MARGIN_MS = 150

function backoffDelay(failures: number) {
  return Math.min(BACKOFF_BASE_MS * 2 ** (failures - 1), BACKOFF_MAX_MS)
}

function toStreamError(error: unknown) {
  return error instanceof StreamError ? error : new StreamError('failed', { cause: error })
}

export function createPlayback({ code, video, delayMs, onState }: PlaybackOptions): Playback {
  let controller: AbortController | null = null
  let source: StreamSource | null = null
  let timer: ReturnType<typeof setTimeout> | undefined
  let destroyed = false
  let hasPlayed = false
  let failures = 0
  let attempt = 0

  function teardown() {
    clearTimeout(timer)
    controller?.abort()
    source?.stop()
    controller = null
    source = null
  }

  function fail(error: StreamError) {
    teardown()
    if (destroyed) return

    if (error.kind === 'no-source') {
      onState({ kind: 'no-source' })
      timer = setTimeout(connect, NO_SOURCE_RETRY_MS)
    } else if (error.kind === 'failed') {
      failures += 1
      if (hasPlayed) {
        attempt += 1
        onState({ kind: 'reconnecting', attempt })
      } else {
        onState({ kind: 'error', reason: 'failed' })
      }
      timer = setTimeout(connect, backoffDelay(failures))
    } else {
      onState({ kind: 'error', reason: error.kind })
    }
  }

  function markPlaying(blocked: boolean) {
    clearTimeout(timer)
    hasPlayed = true
    failures = 0
    attempt = 0
    onState({ kind: 'playing', blocked })
  }

  async function startPlayback(signal: AbortSignal) {
    try {
      await video.play()
    } catch (error) {
      if (signal.aborted) return
      if (error instanceof DOMException && error.name === 'NotAllowedError') {
        markPlaying(true)
      } else {
        fail(toStreamError(error))
      }
      return
    }
    if (delayMs) await new Promise((resolve) => setTimeout(resolve, delayMs + BUFFER_MARGIN_MS))
    if (!signal.aborted) markPlaying(false)
  }

  function connect() {
    teardown()

    const attemptController = new AbortController()
    const { signal } = attemptController
    const attemptSource = createStreamSource({
      path: code,
      delayMs,
      onLost: (error) => {
        if (!signal.aborted) fail(error)
      },
    })
    controller = attemptController
    source = attemptSource

    timer = setTimeout(() => fail(new StreamError('failed')), ATTEMPT_TIMEOUT_MS)
    attemptSource.start(video, signal).then(
      () => startPlayback(signal),
      (error: unknown) => {
        if (!signal.aborted) fail(toStreamError(error))
      },
    )
  }

  connect()

  return {
    retry() {
      if (destroyed) return
      failures = 0
      onState({ kind: 'connecting' })
      connect()
    },
    resume() {
      if (destroyed) return
      video.play().then(
        () => {
          if (!destroyed) onState({ kind: 'playing', blocked: false })
        },
        () => undefined,
      )
    },
    destroy() {
      destroyed = true
      teardown()
    },
  }
}
