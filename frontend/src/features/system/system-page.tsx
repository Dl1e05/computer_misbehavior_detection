import type { ReactNode } from 'react'
import clsx from 'clsx'
import { Link } from '@tanstack/react-router'
import type { components } from '@/shared/api/schema.gen'
import { useAnalyticsStatus } from '@/entities/analytics/use-analytics-status'
import { useDiagnostics } from '@/entities/analytics/use-diagnostics'
import { useReadiness } from '@/entities/analytics/use-readiness'
import { useRemoveLostNode } from '@/entities/analytics/use-remove-lost-node'
import { CAMERA_STATUS_LABEL } from '@/entities/camera/labels'
import { useCameras } from '@/entities/camera/use-cameras'
import { formatIncidentTime } from '@/entities/incident/format'
import { useSession } from '@/app/session'
import { ApiResponseError, isNetworkError } from '@/shared/api/request-error'
import { Button } from '@/shared/ui/button'
import { EmptyState } from '@/shared/ui/empty-state'
import { ErrorState } from '@/shared/ui/error-state'
import { KpiTile } from '@/shared/ui/kpi-tile'
import { LoadingState } from '@/shared/ui/loading-state'
import { PageHeader } from '@/shared/ui/page-header'
import { Panel } from '@/shared/ui/panel'

type ComponentStatus = components['schemas']['ComponentStatus']
type Diagnostics = components['schemas']['DiagnosticsOut']
type AnalyticsNode = components['schemas']['AnalyticsNodeOut']
type DiagnosticNode = components['schemas']['NodeOut']
type Worker = components['schemas']['WorkerOut']
type Camera = components['schemas']['CameraOut']

const COMPONENT_LABEL: Record<keyof components['schemas']['Components'], string> = {
  database: 'База данных',
  events_worker: 'Обработчик событий',
  timers_worker: 'Планировщик таймеров',
  archive_worker: 'Архив видеофрагментов',
  broker: 'Брокер сообщений',
  analytics: 'ML-аналитика',
  media_server: 'Медиасервер',
  clip_storage: 'Хранилище видеофрагментов',
  face_db: 'База лиц',
}

const COMPONENT_STATUS_LABEL: Record<ComponentStatus, string> = {
  ok: 'Работает',
  unreachable: 'Нет связи',
  wrong_schema: 'Неверная схема',
  down: 'Остановлен',
  disconnected: 'Отключен',
  lost: 'Нет heartbeat',
  unknown: 'Нет данных',
}

const LOSS_REASON_LABEL = {
  heartbeat_timeout: 'Истек таймаут heartbeat',
  node_offline: 'Узел сообщил об остановке',
  no_heartbeat_yet: 'Heartbeat еще не получен',
} as const

const WORKER_LABEL: Record<Worker['worker'], string> = {
  events: 'Обработчик событий',
  timers: 'Планировщик таймеров',
  archive: 'Архив видеофрагментов',
}

function dateLabel(value: string | null): string {
  if (value === null) return 'Нет данных'
  const date = new Date(value)
  return Number.isNaN(date.getTime()) ? 'Нет данных' : formatIncidentTime(value)
}

function requestErrorMessage(error: unknown, fallback: string): string {
  if (isNetworkError(error)) return 'Не удалось связаться с сервером. Проверьте подключение к сети.'
  if (error instanceof ApiResponseError && error.status === 403) {
    return 'У вашей учетной записи нет доступа к этим данным.'
  }
  if (error instanceof ApiResponseError && error.status === 401) {
    return 'Сессия завершена. Войдите снова.'
  }
  return fallback
}

function SectionTitle({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="flex flex-wrap items-end justify-between gap-3">
      <h2 className="text-[18px] font-semibold">{title}</h2>
      {children}
    </div>
  )
}

function ComponentStatusBadge({ status }: { status: ComponentStatus }) {
  const good = status === 'ok'
  const neutral = status === 'unknown'

  return (
    <span
      className={clsx(
        'inline-flex min-h-7 items-center gap-2 border px-2.5 text-[12px] font-medium',
        good && 'border-green/50 bg-green/10 text-green',
        neutral && 'border-line bg-raised text-secondary',
        !good && !neutral && 'border-accent-line bg-accent-tint text-accent-soft',
      )}
    >
      <span
        aria-hidden="true"
        className={clsx(
          'size-1.5 flex-none rounded-dot',
          good && 'bg-green',
          neutral && 'bg-muted',
          !good && !neutral && 'bg-accent',
        )}
      />
      {COMPONENT_STATUS_LABEL[status]}
    </span>
  )
}

function InfoRow({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1 border-t border-line-faint py-3 first:border-t-0">
      <dt className="text-[13px] text-secondary">{label}</dt>
      <dd className="m-0 min-w-0 text-right text-[13px] text-ink-soft tabular-nums">{children}</dd>
    </div>
  )
}

function AnalyticsNodeRow({
  node,
  canManage,
  isRemoving,
  onRemove,
  removeError,
}: {
  node: AnalyticsNode
  canManage: boolean
  isRemoving: boolean
  onRemove: () => void
  removeError?: string
}) {
  const online = node.status === 'online'

  return (
    <li className="flex flex-col gap-3 border-t border-line-faint py-4 first:border-t-0 sm:flex-row sm:items-center sm:justify-between">
      <div className="flex min-w-0 flex-col gap-1.5">
        <span className="break-all text-[14px] font-medium">{node.node_id}</span>
        <span className="text-[12px] text-secondary">
          {node.model_version ? `Модель ${node.model_version} · ` : ''}
          Последний heartbeat: {dateLabel(node.last_seen_at)}
        </span>
        {!online && node.lost_reason ? (
          <span className="text-[12px] text-amber">{LOSS_REASON_LABEL[node.lost_reason]}</span>
        ) : null}
      </div>
      <span
        className={clsx(
          'inline-flex min-h-7 w-fit items-center gap-2 border px-2.5 text-[12px] font-medium',
          online
            ? 'border-green/50 bg-green/10 text-green'
            : 'border-accent-line bg-accent-tint text-accent-soft',
        )}
      >
        <span
          aria-hidden="true"
          className={clsx('size-1.5 flex-none rounded-dot', online ? 'bg-green' : 'bg-accent')}
        />
        {online ? 'В сети' : 'Потерян'}
      </span>
      {canManage && !online ? (
        <div className="flex flex-col items-start gap-2 sm:items-end">
          <Button variant="secondary" disabled={isRemoving} onClick={onRemove}>
            {isRemoving ? 'Удаление узла...' : 'Удалить потерянный узел'}
          </Button>
          {removeError ? (
            <p role="alert" className="text-[12px] text-accent-soft">
              {removeError}
            </p>
          ) : null}
        </div>
      ) : null}
    </li>
  )
}

function AnalyticsSection({ canManage }: { canManage: boolean }) {
  const query = useAnalyticsStatus()
  const removeNode = useRemoveLostNode()

  if (query.isPending) return <LoadingState label="Загрузка статуса аналитики" />
  if (query.isError) {
    return (
      <ErrorState
        message={requestErrorMessage(query.error, 'Не удалось загрузить статус аналитики.')}
        onRetry={() => void query.refetch()}
      />
    )
  }

  const status = query.data.status
  const lostNodes = query.data.nodes.filter((node) => node.status === 'lost').length

  return (
    <div className="flex flex-col gap-4">
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
        <KpiTile
          label="АНАЛИТИКА"
          value={status === 'available' ? 'Доступна' : 'Потеряна'}
          tone={status === 'lost' ? 'amber' : 'default'}
          sub={
            query.data.reason
              ? LOSS_REASON_LABEL[query.data.reason]
              : `Обновлено ${dateLabel(query.data.changed_at)}`
          }
        />
        <KpiTile label="УЗЛЫ ML" value={query.data.nodes.length} sub="Зарегистрировано в системе" />
        <KpiTile
          label="ПОТЕРЯННЫЕ УЗЛЫ"
          value={lostNodes}
          tone={lostNodes > 0 ? 'amber' : 'default'}
          sub="Не отправляют события аналитики"
        />
      </div>

      <Panel as="section" aria-label="Узлы ML" className="px-5 py-2 sm:px-6">
        <div className="flex items-center justify-between gap-4 border-b border-line-faint py-4">
          <h3 className="text-[14px] font-semibold">Узлы аналитики</h3>
          <span className="text-right text-[12px] text-secondary">
            Статус изменен {dateLabel(query.data.changed_at)}
          </span>
        </div>
        {query.data.nodes.length === 0 ? (
          <div className="py-4">
            <EmptyState title="ML-узлы еще не зарегистрированы" />
          </div>
        ) : (
          <ul className="m-0 list-none p-0">
            {query.data.nodes.map((node) => (
              <AnalyticsNodeRow
                key={node.node_id}
                node={node}
                canManage={canManage}
                isRemoving={removeNode.isPending && removeNode.variables === node.node_id}
                onRemove={() => removeNode.mutate(node.node_id)}
                removeError={
                  removeNode.isError && removeNode.variables === node.node_id
                    ? requestErrorMessage(removeNode.error, 'Не удалось удалить ML-узел.')
                    : undefined
                }
              />
            ))}
          </ul>
        )}
      </Panel>
    </div>
  )
}

function CameraConnectionBadge({ status }: { status: Camera['status'] }) {
  const online = status === 'online'
  const offline = status === 'offline'

  return (
    <span
      className={clsx(
        'inline-flex min-h-7 items-center gap-2 border px-2.5 text-[12px] font-medium',
        online && 'border-green/50 bg-green/10 text-green',
        offline && 'border-line bg-raised text-secondary',
        !online && !offline && 'border-accent-line bg-accent-tint text-accent-soft',
      )}
    >
      <span
        aria-hidden="true"
        className={clsx(
          'size-1.5 flex-none rounded-dot',
          online && 'bg-green',
          offline && 'bg-muted',
          !online && !offline && 'bg-accent',
        )}
      />
      {CAMERA_STATUS_LABEL[status]}
    </span>
  )
}

function CamerasSection({ enabled }: { enabled: boolean }) {
  const query = useCameras(enabled)

  if (!enabled) return null
  if (query.isPending) return <LoadingState label="Загрузка состояния камер" />
  if (query.isError) {
    return (
      <ErrorState
        message={requestErrorMessage(query.error, 'Не удалось загрузить состояние камер.')}
        onRetry={() => void query.refetch()}
      />
    )
  }

  const cameras = query.data
  const online = cameras.filter((camera) => camera.status === 'online').length
  const offline = cameras.filter((camera) => camera.status === 'offline').length
  const errors = cameras.filter((camera) => camera.status === 'error').length

  return (
    <div className="flex flex-col gap-4">
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
        <KpiTile label="КАМЕРЫ В СЕТИ" value={online} sub="Подключение подтверждено" />
        <KpiTile
          label="КАМЕРЫ НЕ В СЕТИ"
          value={offline}
          tone={offline > 0 ? 'amber' : 'default'}
          sub="Медиасервер не видит поток"
        />
        <KpiTile
          label="ОШИБКИ ПОДКЛЮЧЕНИЯ"
          value={errors}
          tone={errors > 0 ? 'amber' : 'default'}
          sub="Проверьте источник камеры"
        />
      </div>
      {cameras.length === 0 ? (
        <EmptyState title="Камеры не настроены" />
      ) : (
        <Panel as="section" aria-label="Состояние подключений камер" className="px-5 py-2 sm:px-6">
          <ul className="m-0 list-none p-0">
            {cameras.map((camera) => (
              <li
                key={camera.id}
                className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 border-t border-line-faint py-4 first:border-t-0"
              >
                <div className="flex min-w-0 flex-col gap-1">
                  <Link
                    to="/cameras/$cameraId"
                    params={{ cameraId: camera.code }}
                    className="break-all text-[14px] font-medium"
                  >
                    {camera.name} <span className="text-secondary">({camera.code})</span>
                  </Link>
                  <span className="text-[12px] text-secondary">
                    {camera.enabled ? 'Включена в системе' : 'Отключена в системе'}
                    {camera.last_seen_at
                      ? ` · Последняя связь ${dateLabel(camera.last_seen_at)}`
                      : ''}
                  </span>
                </div>
                <CameraConnectionBadge status={camera.status} />
              </li>
            ))}
          </ul>
        </Panel>
      )}
    </div>
  )
}

function ReadinessSection() {
  const query = useReadiness()

  if (query.isPending) return <LoadingState label="Проверка готовности сервисов" />
  if (query.isError) {
    return (
      <ErrorState
        message={requestErrorMessage(query.error, 'Не удалось проверить готовность сервисов.')}
        onRetry={() => void query.refetch()}
      />
    )
  }

  const readiness = query.data
  const state = !readiness.ready || readiness.status === 'down' ? 'down' : readiness.status
  const stateLabel = { ok: 'Готова', degraded: 'Есть нарушения', down: 'Не готова' }[state]
  const components = Object.entries(readiness.components) as [
    keyof components['schemas']['Components'],
    ComponentStatus,
  ][]

  return (
    <Panel as="section" aria-label="Готовность системы" className="px-5 py-4 sm:px-6">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-line-faint pb-4">
        <div>
          <h3 className="text-[14px] font-semibold">Готовность системы</h3>
          <p className="mt-1 text-[12px] text-secondary">Доступность API и связанных сервисов</p>
        </div>
        <span
          className={clsx(
            'inline-flex min-h-8 items-center border px-3 text-[12px] font-semibold',
            state === 'ok' && 'border-green/50 bg-green/10 text-green',
            state === 'degraded' && 'border-amber-line bg-amber-tint text-amber',
            state === 'down' && 'border-accent-line bg-accent-tint text-accent-soft',
          )}
        >
          {stateLabel}
        </span>
      </div>
      <ul className="m-0 grid list-none grid-cols-1 gap-x-8 p-0 sm:grid-cols-2 lg:grid-cols-3">
        {components.map(([key, status]) => (
          <li
            key={key}
            className="flex min-h-[60px] items-center justify-between gap-3 border-b border-line-faint py-3"
          >
            <span className="text-[13px] text-secondary">{COMPONENT_LABEL[key]}</span>
            <ComponentStatusBadge status={status} />
          </li>
        ))}
      </ul>
      {!readiness.ready ? (
        <p role="status" className="mt-4 text-[13px] text-accent-soft">
          API готов к ответам не полностью. Состояния компонентов получены из ответа 503.
        </p>
      ) : null}
    </Panel>
  )
}

function WorkerCard({ worker }: { worker: Worker }) {
  return (
    <Panel as="article" className="px-5 py-2">
      <div className="flex items-center justify-between gap-3 border-b border-line-faint py-4">
        <h4 className="text-[14px] font-semibold">{WORKER_LABEL[worker.worker]}</h4>
        <ComponentStatusBadge status={worker.running ? 'ok' : 'down'} />
      </div>
      <dl className="py-1">
        <InfoRow label="Запущен">{dateLabel(worker.started_at)}</InfoRow>
        <InfoRow label="Последний отчет">{dateLabel(worker.reported_at)}</InfoRow>
        {worker.worker === 'events' ? (
          <>
            <InfoRow label="Брокер">
              {worker.broker_connected === null
                ? 'Нет данных'
                : worker.broker_connected
                  ? 'Подключен'
                  : 'Нет связи'}
            </InfoRow>
            <InfoRow label="Последнее событие">{dateLabel(worker.last_event_at)}</InfoRow>
          </>
        ) : null}
      </dl>
    </Panel>
  )
}

function cameraLabel(camera: Record<string, unknown>, index: number): string {
  const id = typeof camera.camera_id === 'string' ? camera.camera_id : `Камера ${index + 1}`
  const status = typeof camera.status === 'string' ? ` · ${camera.status}` : ''
  return `${id}${status}`
}

function DiagnosticNodeCard({ node }: { node: DiagnosticNode }) {
  const skew =
    node.clock_skew_seconds === null
      ? 'Нет данных'
      : `${node.clock_skew_seconds > 0 ? '+' : ''}${node.clock_skew_seconds.toFixed(1)} с`

  return (
    <Panel as="article" className="px-5 py-2 sm:px-6">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-line-faint py-4">
        <div className="min-w-0">
          <h4 className="break-all text-[14px] font-semibold">{node.node_id}</h4>
          <p className="mt-1 break-all text-[12px] text-secondary">Запуск {node.run_id}</p>
        </div>
        <ComponentStatusBadge status={node.status === 'online' ? 'ok' : 'lost'} />
      </div>
      <dl className="py-1">
        <InfoRow label="Версия модели">{node.model_version ?? 'Нет данных'}</InfoRow>
        <InfoRow label="Последний heartbeat">{dateLabel(node.last_seen_at)}</InfoRow>
        <InfoRow label="Расхождение часов">
          <span className={node.clock_skew_warning ? 'text-amber' : undefined}>
            {skew}
            {node.clock_skew_warning ? ' · требует внимания' : ''}
          </span>
        </InfoRow>
        <InfoRow label="Отброшенные события">{node.dropped_stale ?? 'Нет данных'}</InfoRow>
        <InfoRow label="Камеры">
          {node.cameras.length === 0 ? (
            'Нет данных'
          ) : (
            <ul className="m-0 list-none p-0">
              {node.cameras.map((camera, index) => (
                <li key={`${node.node_id}-${index}`}>{cameraLabel(camera, index)}</li>
              ))}
            </ul>
          )}
        </InfoRow>
      </dl>
    </Panel>
  )
}

function DeadLetters({ diagnostics }: { diagnostics: Diagnostics }) {
  return (
    <Panel as="section" aria-label="Отклоненные события" className="px-5 py-2 sm:px-6">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-line-faint py-4">
        <h3 className="text-[14px] font-semibold">Отклоненные события ML</h3>
        <span className="text-[12px] text-secondary">
          Данные на {dateLabel(diagnostics.checked_at)}
        </span>
      </div>
      <dl className="m-0">
        <InfoRow label="Просроченные таймеры">
          <span className={diagnostics.timers.late > 0 ? 'text-amber' : undefined}>
            {diagnostics.timers.late}
          </span>
        </InfoRow>
        <InfoRow label="Срок самого старого">
          {dateLabel(diagnostics.timers.oldest_deadline_at)}
        </InfoRow>
      </dl>
      {diagnostics.dead_letters.length === 0 ? (
        <p className="border-t border-line-faint py-4 text-[13px] text-secondary">
          Отклоненных событий пока нет.
        </p>
      ) : (
        <div className="overflow-x-auto border-t border-line-faint">
          <table className="w-full min-w-[640px] border-collapse text-left text-[13px]">
            <thead>
              <tr className="text-[11px] tracking-[.08em] text-secondary uppercase">
                <th className="py-3 pr-4 font-medium">Причина</th>
                <th className="py-3 pr-4 font-medium">Всего</th>
                <th className="py-3 pr-4 font-medium">За час</th>
                <th className="py-3 font-medium">Последний отказ</th>
              </tr>
            </thead>
            <tbody>
              {diagnostics.dead_letters.map((entry) => (
                <tr key={entry.failure_code} className="border-t border-line-faint">
                  <td className="py-3 pr-4 font-medium">{entry.failure_code}</td>
                  <td className="py-3 pr-4 tabular-nums">{entry.total}</td>
                  <td className="py-3 pr-4 tabular-nums">{entry.last_hour}</td>
                  <td className="py-3 tabular-nums">{dateLabel(entry.last_received_at)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Panel>
  )
}

function DiagnosticsSection() {
  const query = useDiagnostics()

  if (query.isPending) return <LoadingState label="Загрузка диагностики" />
  if (query.isError) {
    return (
      <ErrorState
        message={requestErrorMessage(query.error, 'Не удалось загрузить диагностику.')}
        onRetry={() => void query.refetch()}
      />
    )
  }

  const diagnostics = query.data
  const workers = diagnostics.workers
  const nodes = diagnostics.ml_nodes

  return (
    <div className="flex flex-col gap-4">
      <DeadLetters diagnostics={diagnostics} />
      {workers !== null ? (
        <section aria-label="Фоновые обработчики" className="flex flex-col gap-3">
          <SectionTitle title="Фоновые обработчики" />
          <div className="grid grid-cols-1 gap-3 xl:grid-cols-2">
            {workers.map((worker) => (
              <WorkerCard key={worker.worker} worker={worker} />
            ))}
          </div>
        </section>
      ) : null}
      {nodes !== null ? (
        <section aria-label="Подробная диагностика ML-узлов" className="flex flex-col gap-3">
          <SectionTitle title="Диагностика ML-узлов" />
          {nodes.length === 0 ? (
            <EmptyState title="ML-узлы еще не зарегистрированы" />
          ) : (
            <div className="grid grid-cols-1 gap-3 xl:grid-cols-2">
              {nodes.map((node) => (
                <DiagnosticNodeCard key={node.node_id} node={node} />
              ))}
            </div>
          )}
        </section>
      ) : null}
    </div>
  )
}

export function SystemPage() {
  const user = useSession()?.user
  const canManageNodes = user?.permissions.includes('ml_nodes.manage') ?? false
  const canViewCameras = user?.permissions.includes('cameras.view') ?? false

  return (
    <div className="flex w-full max-w-[1296px] flex-col gap-7">
      <PageHeader
        eyebrow="АДМИНИСТРИРОВАНИЕ"
        title="Состояние системы"
        subtitle="Статус ML-аналитики, готовность компонентов и диагностика фоновых процессов."
      />
      <section aria-label="Статус аналитики" className="flex flex-col gap-3">
        <SectionTitle title="Аналитика" />
        <AnalyticsSection canManage={canManageNodes} />
      </section>
      <section aria-label="Состояние камер" className="flex flex-col gap-3">
        <SectionTitle title="Состояние камер" />
        <CamerasSection enabled={canViewCameras} />
      </section>
      <section aria-label="Готовность компонентов" className="flex flex-col gap-3">
        <SectionTitle title="Состояние компонентов" />
        <ReadinessSection />
      </section>
      <section aria-label="Диагностика системы" className="flex flex-col gap-3">
        <SectionTitle title="Диагностика" />
        <DiagnosticsSection />
      </section>
    </div>
  )
}
