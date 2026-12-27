import { useEffect, useRef, useState, type RefObject } from 'react'
import { createPlayback, type Playback, type PlayerState } from './playback'

const DISABLED: PlayerState = { kind: 'disabled' }

export function useCameraPlayback(
  code: string,
  enabled: boolean,
  videoRef: RefObject<HTMLVideoElement | null>,
  delayMs?: number,
) {
  const [sessionState, setSessionState] = useState<PlayerState>({ kind: 'connecting' })
  const playbackRef = useRef<Playback | null>(null)

  useEffect(() => {
    const video = videoRef.current
    if (!enabled || !video) return

    const playback = createPlayback({ code, video, delayMs, onState: setSessionState })
    playbackRef.current = playback
    return () => {
      playback.destroy()
      playbackRef.current = null
    }
  }, [code, enabled, videoRef, delayMs])

  return {
    state: enabled ? sessionState : DISABLED,
    retry: () => playbackRef.current?.retry(),
    resume: () => playbackRef.current?.resume(),
  }
}
