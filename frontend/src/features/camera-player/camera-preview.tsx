import { useEffect, useRef, useState, type RefObject } from 'react'
import clsx from 'clsx'
import type { Camera } from '@/entities/camera/model'
import { CAMERA_STATUS_LABEL } from '@/entities/camera/labels'
import { CAMERA_STATUS_DOT } from '@/entities/camera/styles'
import { useCameraPlayback } from './use-camera-playback'
import { useCameraPreviewSlot } from './preview-pool'

function useNearViewport(ref: RefObject<HTMLDivElement | null>) {
  const [nearViewport, setNearViewport] = useState(
    () => typeof IntersectionObserver === 'undefined',
  )

  useEffect(() => {
    const element = ref.current
    if (!element) return
    if (typeof IntersectionObserver === 'undefined') return

    const observer = new IntersectionObserver(
      ([entry]) => setNearViewport(entry?.isIntersecting ?? false),
      { rootMargin: '160px' },
    )
    observer.observe(element)
    return () => observer.disconnect()
  }, [ref])

  return nearViewport
}

export function CameraPreview({ camera }: { camera: Camera }) {
  const frameRef = useRef<HTMLDivElement>(null)
  const videoRef = useRef<HTMLVideoElement>(null)
  const nearViewport = useNearViewport(frameRef)
  const wantsStream = nearViewport && camera.enabled && camera.status === 'online'
  const hasSlot = useCameraPreviewSlot(wantsStream)
  const { state } = useCameraPlayback(camera.code, hasSlot, videoRef)
  const isPlaying = state.kind === 'playing'
  const canShowVideo = isPlaying && !state.blocked

  let message = 'Превью доступно для камер в сети'
  if (!camera.enabled) message = 'Камера отключена'
  else if (camera.status !== 'online') message = CAMERA_STATUS_LABEL[camera.status]
  else if (!nearViewport) message = 'Превью подключится при прокрутке'
  else if (!hasSlot) message = 'Ожидание свободного видеоподключения'
  else if (state.kind === 'connecting') message = 'Подключение к камере'
  else if (state.kind === 'no-source') message = 'Нет видеосигнала'
  else if (state.kind === 'error') message = 'Не удалось подключить видео'
  else if (state.kind === 'reconnecting') message = 'Переподключение к камере'
  else if (state.kind === 'playing' && state.blocked)
    message = 'Нажмите на камеру для воспроизведения'

  return (
    <div
      ref={frameRef}
      role="group"
      className="relative aspect-video overflow-hidden border border-line bg-video"
      aria-label={`Превью камеры ${camera.code}`}
    >
      <video
        ref={videoRef}
        autoPlay
        muted
        playsInline
        className={clsx('absolute inset-0 size-full object-contain', !canShowVideo && 'invisible')}
      />
      {!canShowVideo ? (
        <div
          role="status"
          aria-live="polite"
          className="absolute inset-0 flex items-center justify-center px-4 text-center text-[13px] text-secondary"
        >
          {message}
        </div>
      ) : null}
      <span className="absolute top-2 left-2 bg-overlay px-2 py-1 text-[11px] tracking-[.04em] text-ink">
        {camera.code}
      </span>
      <span className="absolute top-2 right-2 inline-flex items-center gap-1.5 bg-overlay px-2 py-1 text-[11px] text-ink-soft">
        <span
          aria-hidden="true"
          className={clsx(
            'size-1.5 flex-none rounded-dot',
            camera.enabled ? CAMERA_STATUS_DOT[camera.status] : 'bg-muted',
          )}
        />
        {camera.enabled ? CAMERA_STATUS_LABEL[camera.status] : 'Отключена'}
      </span>
    </div>
  )
}
