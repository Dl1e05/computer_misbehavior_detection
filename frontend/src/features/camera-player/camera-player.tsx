import { useId, useRef, type ReactNode, type RefObject } from 'react'
import clsx from 'clsx'
import type { Camera } from '@/entities/camera/model'
import { useFullscreen } from '@/shared/lib/use-fullscreen'
import { Button } from '@/shared/ui/button'
import { CollapseIcon, ExpandIcon, SnapshotIcon } from '@/shared/ui/icons/icons'
import { VisuallyHidden } from '@/shared/ui/visually-hidden'
import { LiveClock } from './live-clock'
import type { PlayerState } from './playback'
import { PlayerOverlay } from './player-overlay'
import { saveSnapshot } from './save-snapshot'
import { useCameraPlayback } from './use-camera-playback'
import { useStreamStats, type StreamStats } from './use-stream-stats'

interface CameraPlayerProps {
  camera: Pick<Camera, 'code' | 'enabled'>
  /** For a caller that needs the picture itself */
  videoRef?: RefObject<HTMLVideoElement | null>
  onStatsChange?: (stats: StreamStats | null) => void
  frameOverlay?: ReactNode
  /** Drawn over the playing video, in fullscreen too */
  liveLayer?: ReactNode
  /** Buttons in the bottom right corner of the playing video */
  liveControls?: ReactNode
  /** Shows the video a little later, so an overlay computed from it keeps up */
  delayMs?: number
  frameAspectRatio?: number | null
  onFrameAspectRatioChange?: (ratio: number | null) => void
}

interface PlayerSessionProps {
  code: string
  enabled: boolean
  /** For a caller that needs the picture itself */
  videoRef?: RefObject<HTMLVideoElement | null>
  onStatsChange?: (stats: StreamStats | null) => void
  frameOverlay?: ReactNode
  liveLayer?: ReactNode
  liveControls?: ReactNode
  delayMs?: number
  frameAspectRatio?: number | null
  onFrameAspectRatioChange?: (ratio: number | null) => void
}

const CHIP_CLASS = 'absolute bg-overlay px-[9px] py-1 text-[12px] leading-4'

const STATUS_CHIP = {
  playing: { label: 'В сети', dot: 'bg-green' },
  connecting: { label: 'Подключение', dot: 'bg-amber' },
  reconnecting: { label: 'Переподключение', dot: 'bg-amber' },
  'no-source': { label: 'Нет сигнала', dot: 'bg-muted' },
  disabled: { label: 'Отключена', dot: 'bg-muted' },
  error: { label: 'Ошибка', dot: 'bg-accent' },
} as const satisfies Record<PlayerState['kind'], { label: string; dot: string }>

function PlayerSession({
  code,
  enabled,
  videoRef: outerRef,
  onStatsChange,
  frameOverlay,
  liveLayer,
  liveControls,
  delayMs,
  frameAspectRatio,
  onFrameAspectRatioChange,
}: PlayerSessionProps) {
  const frameRef = useRef<HTMLDivElement>(null)
  const ownRef = useRef<HTMLVideoElement>(null)
  const videoRef = outerRef ?? ownRef
  const archiveId = useId()
  const archiveNoteId = useId()
  const { state, retry, resume } = useCameraPlayback(code, enabled, videoRef, delayMs)
  const fullscreen = useFullscreen(frameRef)

  const updateFrameAspectRatio = () => {
    const video = videoRef.current
    if (video && video.videoWidth > 0 && video.videoHeight > 0) {
      onFrameAspectRatioChange?.(video.videoWidth / video.videoHeight)
    }
  }

  const isPlaying = state.kind === 'playing'
  const hasFrames = state.kind === 'playing' && !state.blocked
  const chip = STATUS_CHIP[state.kind]
  useStreamStats(videoRef, hasFrames, onStatsChange)

  const handleSnapshot = () => {
    if (videoRef.current) saveSnapshot(videoRef.current, code)
  }

  return (
    <section
      aria-label={`Видео с камеры ${code}`}
      className="flex min-w-0 flex-[999_1_560px] flex-col gap-3"
    >
      <div
        ref={frameRef}
        style={frameAspectRatio ? { aspectRatio: frameAspectRatio } : undefined}
        className={clsx(
          'relative aspect-video overflow-hidden border bg-video',
          isPlaying ? 'border-accent' : 'border-line',
        )}
      >
        <video
          ref={videoRef}
          autoPlay
          muted
          playsInline
          onLoadedMetadata={updateFrameAspectRatio}
          onEmptied={() => onFrameAspectRatioChange?.(null)}
          className={clsx('absolute inset-0 size-full object-contain', !isPlaying && 'invisible')}
        />

        {frameOverlay !== undefined && frameOverlay !== null ? (
          <div className="pointer-events-none absolute inset-0">{frameOverlay}</div>
        ) : null}
        {hasFrames ? liveLayer : null}
        <PlayerOverlay state={state} onRetry={retry} onResume={resume} />

        <span className={clsx(CHIP_CLASS, 'top-3 left-3 tracking-[.04em] text-ink')}>{code}</span>
        <span
          className={clsx(
            CHIP_CLASS,
            'top-3 right-3 inline-flex items-center gap-1.5 text-ink-soft',
          )}
        >
          <span aria-hidden="true" className={clsx('size-1.5 flex-none rounded-dot', chip.dot)} />
          <span>{chip.label}</span>
        </span>
        {isPlaying ? (
          <LiveClock className={clsx(CHIP_CLASS, 'bottom-3 left-3 text-ink-soft tabular-nums')} />
        ) : null}
        {hasFrames && liveControls ? (
          <div className="absolute right-3 bottom-3">{liveControls}</div>
        ) : null}
      </div>

      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-3">
        <div className="flex flex-wrap gap-2">
          <Button
            variant="secondary"
            onClick={fullscreen.toggle}
            disabled={
              !fullscreen.supported || (frameOverlay !== undefined && frameOverlay !== null)
            }
          >
            {fullscreen.isFullscreen ? <CollapseIcon /> : <ExpandIcon />}
            <span>
              {fullscreen.isFullscreen ? 'Выйти из полноэкранного режима' : 'Во весь экран'}
            </span>
          </Button>
          <Button variant="secondary" onClick={handleSnapshot} disabled={!hasFrames}>
            <SnapshotIcon />
            <span>Снимок</span>
          </Button>
        </div>

        <div className="flex items-center gap-2.5">
          <label htmlFor={archiveId} className="text-[13px] text-secondary">
            Архив
          </label>
          <select
            id={archiveId}
            disabled
            aria-describedby={archiveNoteId}
            className="min-h-10 min-w-[184px] border border-field bg-bg px-3 text-[14px] text-ink disabled:cursor-not-allowed disabled:opacity-50"
          >
            <option value="live">Прямой эфир</option>
          </select>
          <span id={archiveNoteId} className="text-[12px] text-muted">
            <VisuallyHidden>
              Архив ожидает API поиска и защищенного воспроизведения записей.
            </VisuallyHidden>
            <span aria-hidden="true">Ждет API</span>
          </span>
        </div>
      </div>
    </section>
  )
}

export function CameraPlayer({
  camera,
  videoRef,
  onStatsChange,
  frameOverlay,
  liveLayer,
  liveControls,
  delayMs,
  frameAspectRatio,
  onFrameAspectRatioChange,
}: CameraPlayerProps) {
  // The key resets the playback state when the camera or its enabled flag changes
  return (
    <PlayerSession
      key={`${camera.code}:${camera.enabled}`}
      code={camera.code}
      enabled={camera.enabled}
      videoRef={videoRef}
      onStatsChange={onStatsChange}
      frameOverlay={frameOverlay}
      liveLayer={liveLayer}
      liveControls={liveControls}
      delayMs={delayMs}
      frameAspectRatio={frameAspectRatio}
      onFrameAspectRatioChange={onFrameAspectRatioChange}
    />
  )
}
