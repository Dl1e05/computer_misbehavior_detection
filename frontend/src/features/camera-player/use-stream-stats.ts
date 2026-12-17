import { useEffect, useEffectEvent, type RefObject } from 'react'

export interface StreamStats {
  width: number
  height: number
  lastFrameAt: Date
}

const REPORT_INTERVAL_MS = 1000

export function useStreamStats(
  videoRef: RefObject<HTMLVideoElement | null>,
  active: boolean,
  onChange: ((stats: StreamStats | null) => void) | undefined,
) {
  const emit = useEffectEvent((stats: StreamStats | null) => onChange?.(stats))

  useEffect(() => {
    const video = videoRef.current
    if (!active || !video) return

    let lastReportAt = 0
    const report = () => {
      const now = Date.now()
      if (now - lastReportAt < REPORT_INTERVAL_MS) return
      lastReportAt = now
      emit({ width: video.videoWidth, height: video.videoHeight, lastFrameAt: new Date(now) })
    }

    if (typeof video.requestVideoFrameCallback === 'function') {
      const onFrame = () => {
        report()
        handle = video.requestVideoFrameCallback(onFrame)
      }
      let handle = video.requestVideoFrameCallback(onFrame)
      return () => {
        video.cancelVideoFrameCallback(handle)
        emit(null)
      }
    }

    video.addEventListener('timeupdate', report)
    return () => {
      video.removeEventListener('timeupdate', report)
      emit(null)
    }
  }, [active, videoRef])
}
