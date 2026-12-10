import { createFileRoute, Link } from '@tanstack/react-router'
import { CAMERA_STATUS_LABEL, CAMERA_SOURCE_TYPE_LABEL } from '@/entities/camera/labels'
import { useCameras } from '@/entities/camera/use-cameras'
import { CameraPreview } from '@/features/camera-player/camera-preview'
import { EmptyState } from '@/shared/ui/empty-state'
import { ErrorState } from '@/shared/ui/error-state'
import { LoadingState } from '@/shared/ui/loading-state'
import { PageHeader } from '@/shared/ui/page-header'

const TITLE = 'Камеры'

function CamerasPage() {
  const cameras = useCameras(true)

  if (cameras.isPending) return <LoadingState label="Загрузка камер" />
  if (cameras.isError) {
    return (
      <ErrorState message="Не удалось загрузить камеры" onRetry={() => void cameras.refetch()} />
    )
  }

  const onlineCount = cameras.data.filter(
    (camera) => camera.enabled && camera.status === 'online',
  ).length
  const enabledCount = cameras.data.filter((camera) => camera.enabled).length

  return (
    <div className="flex w-full max-w-[1296px] flex-col gap-6">
      <PageHeader
        eyebrow="ВИДЕОНАБЛЮДЕНИЕ"
        title={TITLE}
        subtitle={`${onlineCount} в сети из ${enabledCount} включенных`}
      />

      {cameras.data.length === 0 ? (
        <EmptyState title="Камеры еще не добавлены" />
      ) : (
        <ul className="grid w-full grid-cols-[repeat(auto-fit,minmax(min(100%,320px),1fr))] gap-4">
          {cameras.data.map((camera) => (
            <li key={camera.id}>
              <Link
                to="/cameras/$cameraId"
                params={{ cameraId: camera.code }}
                className="group flex h-full flex-col border border-line bg-card text-ink hover:border-accent-line"
              >
                <CameraPreview camera={camera} />
                <span className="flex min-h-[76px] flex-col gap-1.5 px-4 py-3">
                  <span className="text-[15px] leading-[1.35] font-semibold group-hover:text-accent-soft">
                    {camera.name}
                  </span>
                  <span className="flex flex-wrap items-center gap-x-2 text-[12px] text-secondary">
                    <span>{camera.code}</span>
                    <span aria-hidden="true">/</span>
                    <span>{CAMERA_SOURCE_TYPE_LABEL[camera.source_type]}</span>
                    <span aria-hidden="true">/</span>
                    <span>{camera.enabled ? CAMERA_STATUS_LABEL[camera.status] : 'Отключена'}</span>
                  </span>
                </span>
              </Link>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

export const Route = createFileRoute('/_app/cameras/')({
  staticData: { title: TITLE },
  component: CamerasPage,
})
