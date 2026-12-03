import type { StreamSource, StreamSourceOptions } from './stream-source'
import { createWhepSource } from './whep-client'

const MEDIA_BASE_URL = import.meta.env.VITE_MEDIA_BASE_URL || '/media'

export function createStreamSource(options: StreamSourceOptions): StreamSource {
  return createWhepSource({ ...options, baseUrl: MEDIA_BASE_URL })
}
