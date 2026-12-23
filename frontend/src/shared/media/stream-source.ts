export type StreamErrorKind = 'no-source' | 'unauthorized' | 'unsupported' | 'failed'

export class StreamError extends Error {
  readonly kind: StreamErrorKind

  constructor(kind: StreamErrorKind, options?: ErrorOptions) {
    super(kind, options)
    this.name = 'StreamError'
    this.kind = kind
  }
}

export interface StreamSourceOptions {
  path: string
  onLost: (error: StreamError) => void
  /** Hold the picture back by this much, where the browser can (WebRTC jitter buffer) */
  delayMs?: number
}

// A source is single-use: start() resolves once the connection is up, onLost fires if it drops later
export interface StreamSource {
  start: (video: HTMLVideoElement, signal: AbortSignal) => Promise<void>
  stop: () => void
}
