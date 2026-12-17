import { Link } from '@tanstack/react-router'
import { CAMERA_STATUS_LABEL } from '@/entities/camera/labels'
import { useCameras } from '@/entities/camera/use-cameras'
import { ButtonLink } from '@/shared/ui/button-link'
import { EmptyState } from '@/shared/ui/empty-state'
import { ErrorState } from '@/shared/ui/error-state'
import { LoadingState } from '@/shared/ui/loading-state'
import { PageHeader } from '@/shared/ui/page-header'

export function AdminCamerasPage() {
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

  return (
    <div className="flex w-full max-w-[1100px] flex-col gap-6">
      <PageHeader
        eyebrow="АДМИНИСТРИРОВАНИЕ"
        title="Камеры"
        subtitle={`${cameras.data.length} камер, ${onlineCount} подключены`}
        actions={<ButtonLink to="/admin/cameras/new">Добавить камеру</ButtonLink>}
      />

      {cameras.data.length === 0 ? (
        <EmptyState
          title="Камеры еще не добавлены"
          description="Добавьте первую камеру, чтобы настроить ее источник и зоны наблюдения."
          action={<ButtonLink to="/admin/cameras/new">Добавить камеру</ButtonLink>}
        />
      ) : (
        <div className="overflow-x-auto border border-line bg-card">
          <table className="w-full min-w-[620px] border-collapse text-left text-[13px]">
            <thead className="bg-panel text-[11px] tracking-[.1em] text-secondary">
              <tr>
                <th scope="col" className="px-4 py-3 font-medium">
                  Код
                </th>
                <th scope="col" className="px-4 py-3 font-medium">
                  Название
                </th>
                <th scope="col" className="px-4 py-3 font-medium">
                  Статус
                </th>
                <th scope="col" className="px-4 py-3 font-medium">
                  Версия
                </th>
                <th scope="col" className="px-4 py-3 font-medium">
                  <span className="sr-only">Действие</span>
                </th>
              </tr>
            </thead>
            <tbody>
              {cameras.data.map((camera) => (
                <tr key={camera.id} className="border-t border-line">
                  <td className="whitespace-nowrap px-4 py-3 font-medium text-ink tabular-nums">
                    {camera.code}
                  </td>
                  <td className="min-w-[240px] px-4 py-3 text-ink-soft">{camera.name}</td>
                  <td className="whitespace-nowrap px-4 py-3 text-secondary">
                    {camera.enabled ? CAMERA_STATUS_LABEL[camera.status] : 'Отключена'}
                  </td>
                  <td className="px-4 py-3 text-secondary tabular-nums">{camera.version}</td>
                  <td className="whitespace-nowrap px-4 py-3 text-right">
                    <Link
                      to="/admin/cameras/$cameraId"
                      params={{ cameraId: camera.id }}
                      className="text-accent-soft hover:text-ink"
                    >
                      Изменить
                    </Link>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}
