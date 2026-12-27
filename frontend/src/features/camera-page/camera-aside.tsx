import { useState, type ReactNode } from 'react'
import clsx from 'clsx'
import { CAMERA_SOURCE_TYPE_LABEL } from '@/entities/camera/labels'
import type { Camera } from '@/entities/camera/model'
import { useCameraZones } from '@/entities/camera/use-camera-zones'
import { useSession } from '@/app/session'
import { can } from '@/entities/user/permissions'
import { AnalyticsPanel } from '@/features/live-analytics/analytics-panel'
import type { Layers } from '@/features/live-analytics/layers'
import type { LiveAnalytics } from '@/features/live-analytics/use-live-analytics'
import type { StreamStats } from '@/features/camera-player/use-stream-stats'
import { EmptyState } from '@/shared/ui/empty-state'
import { LoadingState } from '@/shared/ui/loading-state'

interface CameraInfoProps {
  camera: Camera
  stats: StreamStats | null
}

interface CameraAsideProps extends CameraInfoProps {
  analytics: LiveAnalytics
  layers: Layers
  onToggleLayer: (id: keyof Layers) => void
}

const TABS = [
  { id: 'analytics', label: 'Аналитика' },
  { id: 'info', label: 'Сведения' },
  { id: 'zones', label: 'Зоны' },
  { id: 'events', label: 'События' },
] as const

type TabId = (typeof TABS)[number]['id']

const FRAME_TIME_FORMAT = new Intl.DateTimeFormat('ru-RU', {
  hour: '2-digit',
  minute: '2-digit',
  second: '2-digit',
  hourCycle: 'h23',
})

const DATE_TIME_FORMAT = new Intl.DateTimeFormat('ru-RU', {
  dateStyle: 'medium',
  timeStyle: 'medium',
})

function InfoRow({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex items-baseline justify-between gap-3 border-t border-line py-3 text-[13px] first:border-t-0">
      <dt className="flex-none text-secondary">{label}</dt>
      <dd className="min-w-0 text-right text-ink-soft tabular-nums">{children}</dd>
    </div>
  )
}

function CameraInfo({ camera, stats }: CameraInfoProps) {
  return (
    <dl className="flex flex-col">
      <InfoRow label="Код">{camera.code}</InfoRow>
      <InfoRow label="Источник">{CAMERA_SOURCE_TYPE_LABEL[camera.source_type]}</InfoRow>
      <InfoRow label="Поток">{stats ? `${stats.width}x${stats.height}` : '-'}</InfoRow>
      <InfoRow label="Последний кадр">
        {stats ? FRAME_TIME_FORMAT.format(stats.lastFrameAt) : '-'}
      </InfoRow>
      <InfoRow label="Последнее подключение">
        {camera.last_seen_at ? DATE_TIME_FORMAT.format(new Date(camera.last_seen_at)) : '-'}
      </InfoRow>
    </dl>
  )
}

export function CameraAside({ camera, stats, analytics, layers, onToggleLayer }: CameraAsideProps) {
  const [tab, setTab] = useState<TabId>('analytics')
  const session = useSession()
  const canViewZones = session !== null && can(session.user, 'zones.view')
  const zones = useCameraZones(camera.id, canViewZones && tab === 'zones')

  return (
    <aside
      aria-label="Сведения о камере"
      className="max-w-[440px] min-w-0 flex-[1_1_340px] border border-line bg-card"
    >
      <div role="group" aria-label="Разделы" className="flex flex-wrap border-b border-line px-3">
        {TABS.map(({ id, label }) => (
          <button
            key={id}
            type="button"
            aria-pressed={tab === id}
            onClick={() => setTab(id)}
            className={clsx(
              '-mb-px inline-flex min-h-11 cursor-pointer items-center border-b-2 bg-transparent px-2 text-[14px]',
              tab === id
                ? 'border-accent font-semibold text-ink'
                : 'border-transparent font-medium text-nav',
            )}
          >
            {label}
          </button>
        ))}
      </div>

      <div className="px-5 pt-1 pb-5">
        {tab === 'analytics' ? (
          <AnalyticsPanel
            enabled={camera.enabled}
            analytics={analytics}
            layers={layers}
            onToggleLayer={onToggleLayer}
          />
        ) : tab === 'info' ? (
          <CameraInfo camera={camera} stats={stats} />
        ) : tab === 'zones' ? (
          !canViewZones ? (
            <EmptyState title="Нет доступа к зонам этой камеры" />
          ) : zones.isPending ? (
            <LoadingState label="Загрузка зон" />
          ) : zones.isError ? (
            <EmptyState title="Не удалось загрузить зоны" />
          ) : zones.data.length === 0 ? (
            <EmptyState title="Для этой камеры зоны не заданы" />
          ) : (
            <ul className="flex flex-col pt-2">
              {zones.data.map((zone) => (
                <li
                  key={zone.id}
                  className="flex items-center justify-between gap-3 border-t border-line py-3 text-[13px] first:border-t-0"
                >
                  <span className="text-ink-soft">{zone.name}</span>
                  <span className="text-secondary">{zone.active ? 'Активна' : 'Отключена'}</span>
                </li>
              ))}
            </ul>
          )
        ) : (
          <div className="pt-3">
            <EmptyState title="Появится после подключения API" />
          </div>
        )}
      </div>
    </aside>
  )
}
