import { useRef, useState, type ReactNode } from 'react'
import { Link } from '@tanstack/react-router'
import clsx from 'clsx'
import { CAMERA_STATUS_LABEL } from '@/entities/camera/labels'
import type { Camera } from '@/entities/camera/model'
import { CAMERA_STATUS_DOT } from '@/entities/camera/styles'
import { useCamera } from '@/entities/camera/use-camera'
import { useCameraStatus } from '@/entities/camera/use-cameras'
import { CameraPlayer } from '@/features/camera-player/camera-player'
import { LiveControls } from '@/features/live-analytics/live-controls'
import { LiveOverlay } from '@/features/live-analytics/live-overlay'
import { useLayers } from '@/features/live-analytics/layers'
import { useLiveAnalytics } from '@/features/live-analytics/use-live-analytics'
import type { StreamStats } from '@/features/camera-player/use-stream-stats'
import { ButtonLink } from '@/shared/ui/button-link'
import { EmptyState } from '@/shared/ui/empty-state'
import { ErrorState } from '@/shared/ui/error-state'
import { LoadingState } from '@/shared/ui/loading-state'
import { PageHeader } from '@/shared/ui/page-header'
import { CameraAside } from './camera-aside'
import { FightCandidateCard } from './fight-candidate-card'
import { useFightCandidate } from './use-fight-candidate'

function PageFrame({ code, children }: { code: string; children: ReactNode }) {
  return (
    <div className="flex w-full max-w-[1296px] flex-col gap-6">
      <nav
        aria-label="Хлебные крошки"
        className="-mb-2 flex flex-wrap items-center gap-2 text-[13px]"
      >
        <Link
          to="/cameras"
          className="inline-flex min-h-9 items-center text-nav hover:text-accent-soft"
        >
          Камеры
        </Link>
        <span aria-hidden="true" className="text-muted">
          /
        </span>
        <span aria-current="page" className="text-ink tabular-nums">
          {code}
        </span>
      </nav>
      {children}
    </div>
  )
}

function CameraSubtitle({ camera }: { camera: Camera }) {
  const label = camera.enabled ? CAMERA_STATUS_LABEL[camera.status] : 'Отключена'
  const dot = camera.enabled ? CAMERA_STATUS_DOT[camera.status] : 'bg-muted'

  return (
    <span className="flex flex-wrap items-center gap-x-2">
      <span>{camera.code} /</span>
      <span className="inline-flex items-center gap-2 text-ink-soft">
        <span aria-hidden="true" className={clsx('size-1.5 flex-none rounded-dot', dot)} />
        <span>{label}</span>
      </span>
    </span>
  )
}

// The ML node needs this long for a frame: the video waits, and the boxes sit on the people
const LIVE_DELAY_MS = 350

function CameraWorkspace({ camera }: { camera: Camera }) {
  const [stats, setStats] = useState<StreamStats | null>(null)
  const [aspectRatio, setAspectRatio] = useState<number | null>(null)
  const analytics = useLiveAnalytics(camera.code, camera.enabled)
  const { layers, toggle } = useLayers()
  const videoRef = useRef<HTMLVideoElement>(null)
  const fight = useFightCandidate(camera.id, analytics.subscribe, videoRef)

  return (
    <div className="flex flex-wrap items-start gap-6">
      <CameraPlayer
        camera={camera}
        videoRef={videoRef}
        onStatsChange={setStats}
        onFrameAspectRatioChange={setAspectRatio}
        delayMs={LIVE_DELAY_MS}
        liveLayer={
          <>
            {aspectRatio ? (
              <LiveOverlay
                cameraId={camera.id}
                analytics={analytics}
                layers={layers}
                aspectRatio={aspectRatio}
              />
            ) : null}
            {fight.candidate ? (
              <FightCandidateCard
                key={fight.candidate.participantId}
                candidate={fight.candidate}
                onClose={fight.close}
              />
            ) : null}
          </>
        }
        liveControls={<LiveControls analytics={analytics} layers={layers} onToggleLayer={toggle} />}
      />
      <CameraAside
        camera={camera}
        stats={stats}
        analytics={analytics}
        layers={layers}
        onToggleLayer={toggle}
      />
    </div>
  )
}

export function CameraPage({ code }: { code: string }) {
  const { data: camera, isPending, isError, refetch } = useCamera(code)
  const status = useCameraStatus(camera?.id, camera !== undefined)

  if (isPending) {
    return (
      <PageFrame code={code}>
        <LoadingState label="Загрузка камеры" />
      </PageFrame>
    )
  }

  if (isError) {
    return (
      <PageFrame code={code}>
        <ErrorState message="Не удалось загрузить камеру" onRetry={() => void refetch()} />
      </PageFrame>
    )
  }

  if (!camera) {
    return (
      <PageFrame code={code}>
        <PageHeader eyebrow="КАМЕРА" title="Камера не найдена" />
        <EmptyState
          title="Такой камеры нет в системе"
          description={`Камеры с кодом ${code} не существует. Проверьте ссылку или выберите камеру из списка.`}
          action={<ButtonLink to="/cameras">К списку камер</ButtonLink>}
        />
      </PageFrame>
    )
  }

  const currentCamera = status.data
    ? { ...camera, status: status.data.status, last_seen_at: status.data.last_seen_at }
    : camera

  return (
    <PageFrame code={code}>
      <PageHeader
        eyebrow="КАМЕРА"
        title={currentCamera.name}
        subtitle={<CameraSubtitle camera={currentCamera} />}
      />
      <CameraWorkspace key={currentCamera.code} camera={currentCamera} />
    </PageFrame>
  )
}
