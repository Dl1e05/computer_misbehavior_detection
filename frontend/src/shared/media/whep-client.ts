import { StreamError, type StreamSource, type StreamSourceOptions } from './stream-source'

const ICE_GATHERING_TIMEOUT_MS = 2000
const DISCONNECT_GRACE_MS = 3000

interface WhepSourceOptions extends StreamSourceOptions {
  baseUrl: string
}

function waitForIceGathering(connection: RTCPeerConnection, signal: AbortSignal) {
  if (connection.iceGatheringState === 'complete') return Promise.resolve()

  return new Promise<void>((resolve) => {
    const timer = setTimeout(finish, ICE_GATHERING_TIMEOUT_MS)
    connection.addEventListener('icegatheringstatechange', onChange)
    signal.addEventListener('abort', finish)

    function onChange() {
      if (connection.iceGatheringState === 'complete') finish()
    }

    function finish() {
      clearTimeout(timer)
      connection.removeEventListener('icegatheringstatechange', onChange)
      signal.removeEventListener('abort', finish)
      resolve()
    }
  })
}

function toStreamError(error: unknown, signal: AbortSignal) {
  if (signal.aborted) return signal.reason
  if (error instanceof StreamError) return error
  return new StreamError('failed', { cause: error })
}

export function createWhepSource({
  baseUrl,
  path,
  onLost,
  delayMs,
}: WhepSourceOptions): StreamSource {
  const base = new URL(baseUrl, window.location.href)
  const basePath = base.pathname.replace(/\/+$/, '')
  const endpoint = `${base.origin}${basePath}/${encodeURIComponent(path)}/whep`

  let video: HTMLVideoElement | null = null
  let stream: MediaStream | null = null
  let connection: RTCPeerConnection | null = null
  let sessionUrl: string | null = null
  let stopped = false
  let up = false
  let failConnecting: ((error: StreamError) => void) | null = null
  let disconnectTimer: ReturnType<typeof setTimeout> | undefined

  function resolveSessionUrl(location: string) {
    // MediaMTX answers with a root-absolute path that lacks our proxy prefix
    if (location.startsWith('/') && !location.startsWith('//')) {
      return `${base.origin}${basePath}${location}`
    }
    return new URL(location, endpoint).href
  }

  function stop() {
    stopped = true
    clearTimeout(disconnectTimer)
    if (connection) {
      connection.onconnectionstatechange = null
      connection.ontrack = null
      connection.close()
      connection = null
    }
    if (video && stream && video.srcObject === stream) video.srcObject = null
    if (sessionUrl) {
      void fetch(sessionUrl, { method: 'DELETE', keepalive: true }).catch(() => undefined)
      sessionUrl = null
    }
  }

  function onConnectionBroken() {
    if (stopped) return
    if (!up) {
      failConnecting?.(new StreamError('failed'))
      return
    }
    stop()
    onLost(new StreamError('failed'))
  }

  function throwIfCancelled(signal: AbortSignal) {
    signal.throwIfAborted()
    if (stopped) throw new DOMException('Stream source stopped', 'AbortError')
  }

  async function sendOffer(sdp: string, signal: AbortSignal) {
    const response = await fetch(endpoint, {
      method: 'POST',
      headers: { 'Content-Type': 'application/sdp' },
      body: sdp,
      signal,
    })

    if (response.status === 404) throw new StreamError('no-source')
    if (response.status === 401 || response.status === 403) throw new StreamError('unauthorized')
    if (!response.ok) throw new StreamError('failed')

    const location = response.headers.get('Location')
    if (location) sessionUrl = resolveSessionUrl(location)
    return response.text()
  }

  function watchConnection(peer: RTCPeerConnection, signal: AbortSignal) {
    return new Promise<void>((resolve, reject) => {
      failConnecting = reject
      signal.addEventListener('abort', () => reject(signal.reason), { once: true })

      peer.onconnectionstatechange = () => {
        switch (peer.connectionState) {
          case 'connected':
            clearTimeout(disconnectTimer)
            up = true
            resolve()
            break
          case 'disconnected':
            disconnectTimer = setTimeout(onConnectionBroken, DISCONNECT_GRACE_MS)
            break
          case 'failed':
          case 'closed':
            onConnectionBroken()
            break
        }
      }
    })
  }

  async function start(element: HTMLVideoElement, signal: AbortSignal) {
    if (typeof RTCPeerConnection === 'undefined') throw new StreamError('unsupported')

    const peer = new RTCPeerConnection()
    const media = new MediaStream()
    video = element
    stream = media
    connection = peer
    element.srcObject = media

    try {
      peer.addTransceiver('video', { direction: 'recvonly' })
      peer.addTransceiver('audio', { direction: 'recvonly' })
      peer.ontrack = ({ track, receiver }) => {
        if (delayMs !== undefined && 'jitterBufferTarget' in receiver) {
          receiver.jitterBufferTarget = delayMs
        }
        media.addTrack(track)
        track.onended = onConnectionBroken
      }

      await peer.setLocalDescription(await peer.createOffer())
      throwIfCancelled(signal)
      await waitForIceGathering(peer, signal)
      throwIfCancelled(signal)

      const offer = peer.localDescription
      if (!offer) throw new StreamError('failed')
      const answer = await sendOffer(offer.sdp, signal)
      throwIfCancelled(signal)

      const connected = watchConnection(peer, signal)
      await peer.setRemoteDescription({ type: 'answer', sdp: answer })
      throwIfCancelled(signal)
      await connected
    } catch (error) {
      stop()
      throw toStreamError(error, signal)
    }
  }

  return { start, stop }
}
