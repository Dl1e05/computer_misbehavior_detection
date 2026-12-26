import { useQuery } from '@tanstack/react-query'
import { Link } from '@tanstack/react-router'
import type { components } from '@/shared/api/schema.gen'
import { useSession } from '@/app/session'
import { useAnalyticsStatus } from '@/entities/analytics/use-analytics-status'
import { useCameras } from '@/entities/camera/use-cameras'
import { defaultStatuses } from '@/entities/incident/feed-filters'
import { formatIncidentTime } from '@/entities/incident/format'
import { SEVERITY_LABEL, TYPE_LABEL } from '@/entities/incident/labels'
import { useActiveIncidentsCount } from '@/entities/incident/use-active-incidents-badge'
import type { IncidentStatus } from '@/entities/incident/model'
import { can } from '@/entities/user/permissions'
import { apiClient } from '@/shared/api/client'
import {
  ApiResponseError,
  responseErrorMessage,
  retryServerErrors,
} from '@/shared/api/request-error'
import { Button } from '@/shared/ui/button'
import { EmptyState } from '@/shared/ui/empty-state'
import { ErrorState } from '@/shared/ui/error-state'
import { KpiTile } from '@/shared/ui/kpi-tile'
import { LoadingState } from '@/shared/ui/loading-state'
import { PageHeader } from '@/shared/ui/page-header'
import { Panel } from '@/shared/ui/panel'
import { SeverityIcon } from '@/shared/ui/severity-icon'
import { StatusBadge } from '@/shared/ui/status-badge'

type IncidentSummary = components['schemas']['IncidentSummary']
type FeedPage = components['schemas']['FeedPage']

const DAY_MS = 24 * 60 * 60 * 1000
const RECENT_LIMIT = 50
const REFRESH_INTERVAL_MS = 30_000

async function fetchRecentIncidents(
  status: IncidentStatus[] | undefined,
  signal: AbortSignal,
): Promise<FeedPage> {
  const to = new Date()
  const from = new Date(to.getTime() - DAY_MS)
  const result = await apiClient.GET('/api/v1/incidents', {
    params: {
      query: {
        from: from.toISOString(),
        to: to.toISOString(),
        limit: RECENT_LIMIT,
        sort: 'newest',
        status,
      },
    },
    signal,
  })
  if (!result.response.ok || result.data === undefined) {
    throw new ApiResponseError(result.response.status, result.error)
  }
  return result.data
}

function useRecentIncidents(enabled: boolean, status: IncidentStatus[] | undefined) {
  return useQuery({
    queryKey: ['incidents', 'overview', status],
    enabled,
    refetchInterval: REFRESH_INTERVAL_MS,
    retry: retryServerErrors,
    queryFn: ({ signal }) => fetchRecentIncidents(status, signal),
  })
}

function sortByOccurredAt(items: IncidentSummary[]): IncidentSummary[] {
  return [...items].sort(
    (left, right) =>
      Date.parse(right.occurred_at) - Date.parse(left.occurred_at) ||
      right.id.localeCompare(left.id),
  )
}

function IncidentRow({ incident }: { incident: IncidentSummary }) {
  return (
    <Link
      to="/incidents/$incidentId"
      params={{ incidentId: incident.id }}
      className="grid gap-3 border border-line bg-card p-4 text-ink transition-colors hover:border-field focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent sm:grid-cols-[minmax(0,1fr)_auto] sm:items-center"
    >
      <span className="flex min-w-0 items-center gap-3">
        <SeverityIcon type={incident.incident_type} severity={incident.severity} />
        <span className="flex min-w-0 flex-col gap-1.5">
          <span className="truncate text-[14px] font-semibold">
            {TYPE_LABEL[incident.incident_type]}
          </span>
          <span className="truncate text-[13px] text-secondary">
            {incident.camera.name} ({incident.camera.code})
          </span>
        </span>
      </span>
      <span className="flex flex-wrap items-center gap-x-4 gap-y-2 sm:justify-end">
        <span className="text-[12px] font-medium text-secondary">
          {SEVERITY_LABEL[incident.severity]}
        </span>
        <StatusBadge status={incident.status} />
        <time dateTime={incident.occurred_at} className="text-[13px] tabular-nums text-secondary">
          {formatIncidentTime(incident.occurred_at)}
        </time>
      </span>
    </Link>
  )
}

function RecentIncidents({ query }: { query: ReturnType<typeof useRecentIncidents> }) {
  if (query.isPending) return <LoadingState label="Загрузка событий за сутки" />

  if (!query.data) {
    return (
      <ErrorState
        message={responseErrorMessage(query.error, 'Не удалось загрузить недавние события.')}
        onRetry={() => void query.refetch()}
      />
    )
  }

  const items = sortByOccurredAt(query.data.items)
  const refreshError = query.isRefetchError ? (
    <ErrorState
      message={responseErrorMessage(query.error, 'Не удалось обновить недавние события.')}
      onRetry={() => void query.refetch()}
    />
  ) : null

  if (items.length === 0) {
    return (
      <>
        {refreshError}
        {query.isRefetchError ? null : <EmptyState title="За последние 24 часа событий нет" />}
      </>
    )
  }

  return (
    <>
      {refreshError}
      <p role="status" className="text-[13px] text-secondary">
        Показано {items.length} записей за последние 24 часа. Сначала показаны новые события.
        {query.data.next_cursor ? ' Выборка ограничена; полный список есть в журнале.' : ''}
      </p>
      <ul aria-label="Недавние инциденты" className="flex flex-col gap-3">
        {items.map((incident) => (
          <li key={incident.id}>
            <IncidentRow incident={incident} />
          </li>
        ))}
      </ul>
    </>
  )
}

export function Overview() {
  const session = useSession()
  const canViewIncidents = session !== null && can(session.user, 'incidents.view')
  const canViewCameras = session !== null && can(session.user, 'cameras.view')
  const recent = useRecentIncidents(canViewIncidents, defaultStatuses(session?.user))
  const active = useActiveIncidentsCount(canViewIncidents)
  const cameras = useCameras(canViewCameras)
  const analytics = useAnalyticsStatus(canViewCameras)
  const recentItems = recent.data?.items.length
  const onlineCameraCount =
    cameras.data?.filter((camera) => camera.enabled && camera.status === 'online').length ?? 0
  const activeValue = active.isError
    ? 'Недоступно'
    : active.isPending
      ? 'Загрузка'
      : (active.data?.count ?? 0)
  const recentValue = recent.isError
    ? 'Недоступно'
    : recent.isPending
      ? 'Загрузка'
      : `${recentItems ?? 0}${recent.data?.next_cursor ? '+' : ''}`
  const cameraValue = cameras.isError
    ? 'Недоступно'
    : cameras.isPending
      ? 'Загрузка'
      : onlineCameraCount
  const analyticsValue = analytics.isError
    ? 'Недоступно'
    : analytics.isPending
      ? 'Загрузка'
      : analytics.data?.status === 'available'
        ? 'Доступна'
        : 'Нет связи'

  return (
    <div className="flex w-full max-w-[1296px] flex-col gap-8">
      <PageHeader
        eyebrow="ОПЕРАТИВНАЯ СВОДКА"
        title="Обзор"
        subtitle="Инциденты, камеры и состояние видеоаналитики обновляются по данным сервера."
      />

      <section aria-label="Сводные показатели" className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <KpiTile
          label="Ожидают обработки"
          value={
            active.isError ? activeValue : active.data?.hasMore ? `${activeValue}+` : activeValue
          }
          sub={
            active.isError
              ? 'Не удалось получить число новых инцидентов и инцидентов в работе.'
              : 'Статусы NEW и IN_PROGRESS; при большом объеме показан предел выборки.'
          }
        />
        <KpiTile
          label="События за сутки"
          value={recentValue}
          sub="Число полученных записей; знак + означает, что выборка ограничена."
        />
        <KpiTile
          label="Камеры онлайн"
          value={cameraValue}
          sub={
            cameras.isError
              ? 'Не удалось загрузить список камер.'
              : 'Включенные камеры со статусом online.'
          }
        />
        <KpiTile
          label="Видеоаналитика"
          value={analyticsValue}
          tone={analytics.data?.status === 'lost' ? 'amber' : 'default'}
          sub={
            analytics.isError
              ? 'Не удалось получить состояние аналитики.'
              : analytics.data?.reason === 'no_heartbeat_yet'
                ? 'Ожидается первый heartbeat.'
                : analytics.data?.reason === 'heartbeat_timeout'
                  ? 'Истекло время ожидания heartbeat.'
                  : analytics.data?.reason === 'node_offline'
                    ? 'Узел сообщил о завершении работы.'
                    : analytics.data
                      ? `Узлов: ${analytics.data.nodes.length}`
                      : 'Состояние аналитики.'
          }
        />
      </section>

      {active.isError || cameras.isError || analytics.isError ? (
        <div className="flex flex-wrap gap-2">
          {active.isError ? (
            <Button variant="secondary" onClick={() => void active.refetch()}>
              Повторить загрузку инцидентов
            </Button>
          ) : null}
          {cameras.isError ? (
            <Button variant="secondary" onClick={() => void cameras.refetch()}>
              Повторить загрузку камер
            </Button>
          ) : null}
          {analytics.isError ? (
            <Button variant="secondary" onClick={() => void analytics.refetch()}>
              Повторить загрузку аналитики
            </Button>
          ) : null}
        </div>
      ) : null}

      <Panel as="section" aria-label="Недавние события" className="flex flex-col gap-4 p-4 sm:p-5">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <h2 className="text-[17px] font-semibold">Недавние события</h2>
            <p className="mt-1 text-[13px] text-secondary">
              За последние 24 часа, максимум 50 записей. При большом объеме страница может не
              содержать самые новые события.
            </p>
          </div>
          <Link
            to="/incidents"
            className="text-[13px] text-secondary underline decoration-line underline-offset-4 hover:text-ink focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
          >
            Открыть журнал
          </Link>
        </div>
        <RecentIncidents query={recent} />
      </Panel>
    </div>
  )
}
