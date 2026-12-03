import { useState, type ReactNode } from 'react'
import clsx from 'clsx'
import { CAMERA_SOURCE_TYPE_LABEL } from '@/entities/camera/labels'
import type { Camera } from '@/entities/camera/model'
import type { StreamStats } from '@/features/camera-player/use-stream-stats'
import { EmptyState } from '@/shared/ui/empty-state'

interface CameraAsideProps {
  camera: Camera
  stats: StreamStats | null
}

const TABS = [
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

function InfoRow({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex items-baseline justify-between gap-3 border-t border-line py-3 text-[13px] first:border-t-0">
      <dt className="flex-none text-secondary">{label}</dt>
      <dd className="min-w-0 text-right text-ink-soft tabular-nums">{children}</dd>
    </div>
  )
}

function CameraInfo({ camera, stats }: CameraAsideProps) {
  return (
    <dl className="flex flex-col">
      <InfoRow label="Помещение">{camera.room}</InfoRow>
      <InfoRow label="Источник">{CAMERA_SOURCE_TYPE_LABEL[camera.sourceType]}</InfoRow>
      <InfoRow label="Поток">{stats ? `${stats.width}x${stats.height}` : '-'}</InfoRow>
      <InfoRow label="Последний кадр">
        {stats ? FRAME_TIME_FORMAT.format(stats.lastFrameAt) : '-'}
      </InfoRow>
    </dl>
  )
}

export function CameraAside({ camera, stats }: CameraAsideProps) {
  const [tab, setTab] = useState<TabId>('info')

  return (
    <aside
      aria-label="Сведения о камере"
      className="max-w-[440px] min-w-0 flex-[1_1_340px] border border-line bg-card"
    >
      <div
        role="group"
        aria-label="Разделы"
        className="flex flex-wrap gap-x-1 border-b border-line px-2"
      >
        {TABS.map(({ id, label }) => (
          <button
            key={id}
            type="button"
            aria-pressed={tab === id}
            onClick={() => setTab(id)}
            className={clsx(
              '-mb-px inline-flex min-h-11 cursor-pointer items-center border-b-2 bg-transparent px-3 text-[14px]',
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
        {tab === 'info' ? (
          <CameraInfo camera={camera} stats={stats} />
        ) : (
          <div className="pt-3">
            <EmptyState title="Появится после подключения API" />
          </div>
        )}
      </div>
    </aside>
  )
}
