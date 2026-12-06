import { useInfiniteQuery } from '@tanstack/react-query'
import { Link } from '@tanstack/react-router'
import type { components } from '@/shared/api/schema.gen'
import { apiClient } from '@/shared/api/client'
import { ApiResponseError, responseErrorMessage } from '@/shared/api/request-error'
import { formatIncidentTime } from '@/entities/incident/format'
import { SEVERITY_LABEL, TYPE_LABEL } from '@/entities/incident/labels'
import { Button } from '@/shared/ui/button'
import { EmptyState } from '@/shared/ui/empty-state'
import { ErrorState } from '@/shared/ui/error-state'
import { PageHeader } from '@/shared/ui/page-header'
import { SeverityIcon } from '@/shared/ui/severity-icon'
import { StatusBadge } from '@/shared/ui/status-badge'
import { CameraIcon } from '@/shared/ui/icons/icons'
import { LoadingState } from '@/shared/ui/loading-state'

type IncidentSummary = components['schemas']['IncidentSummary']
type FeedPage = components['schemas']['FeedPage']

function IncidentLink({ incident }: { incident: IncidentSummary }) {
  const occurredAt = formatIncidentTime(incident.occurred_at)

  return (
    <Link
      to="/incidents/$incidentId"
      params={{ incidentId: incident.id }}
      className="grid gap-4 border border-line bg-card p-4 text-ink transition-colors hover:border-field focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent sm:grid-cols-[minmax(0,1fr)_auto] sm:items-center sm:p-5"
    >
      <span className="flex min-w-0 items-center gap-4">
        <SeverityIcon type={incident.incident_type} severity={incident.severity} />
        <span className="flex min-w-0 flex-col gap-2">
          <span className="text-[15px] leading-[1.35] font-semibold">
            {TYPE_LABEL[incident.incident_type]}
          </span>
          <span className="flex min-w-0 items-center gap-1.5 text-[13px] text-secondary">
            <CameraIcon size={16} className="flex-none" />
            <span className="truncate">{incident.camera.name}</span>
            <span className="flex-none">({incident.camera.code})</span>
          </span>
        </span>
      </span>

      <span className="flex flex-wrap items-center gap-x-4 gap-y-2 sm:justify-end">
        <span className="text-[12px] font-medium text-secondary">
          {SEVERITY_LABEL[incident.severity]}
        </span>
        <StatusBadge status={incident.status} />
        <time dateTime={incident.occurred_at} className="text-[13px] tabular-nums text-secondary">
          {occurredAt}
        </time>
      </span>
    </Link>
  )
}

async function fetchIncidentPage(
  cursor: string | undefined,
  signal: AbortSignal,
): Promise<FeedPage> {
  const result = await apiClient.GET('/api/v1/incidents', {
    params: { query: cursor ? { cursor } : {} },
    signal,
  })
  if (!result.response.ok || result.data === undefined) {
    throw new ApiResponseError(result.response.status)
  }
  return result.data
}

export function IncidentFeed() {
  const query = useInfiniteQuery({
    queryKey: ['incidents', 'feed'],
    initialPageParam: undefined as string | undefined,
    queryFn: ({ pageParam, signal }) => fetchIncidentPage(pageParam, signal),
    getNextPageParam: (page) => page.next_cursor ?? undefined,
  })

  const incidents = query.data?.pages.flatMap((page) => page.items) ?? []

  return (
    <div className="flex w-full max-w-[1296px] flex-col gap-8">
      <PageHeader eyebrow="ЖУРНАЛ" title="Инциденты" />

      {query.isPending ? <LoadingState label="Загрузка инцидентов" /> : null}

      {query.isError && !query.data ? (
        <ErrorState
          message={responseErrorMessage(query.error, 'Не удалось загрузить инциденты.')}
          onRetry={() => void query.refetch()}
        />
      ) : null}

      {!query.isPending && query.data ? (
        <>
          {incidents.length === 0 && !query.hasNextPage ? (
            <EmptyState
              title="Инцидентов пока нет"
              description="Новые события появятся здесь после обработки системой."
            />
          ) : null}

          {incidents.length > 0 ? (
            <ul aria-label="Список инцидентов" className="flex flex-col gap-3">
              {incidents.map((incident) => (
                <li key={incident.id}>
                  <IncidentLink incident={incident} />
                </li>
              ))}
            </ul>
          ) : null}

          {query.isFetchNextPageError ? (
            <ErrorState
              message={responseErrorMessage(
                query.error,
                'Не удалось загрузить следующую страницу.',
              )}
              onRetry={() => void query.fetchNextPage()}
            />
          ) : query.hasNextPage ? (
            <Button
              variant="secondary"
              className="self-start"
              disabled={query.isFetchingNextPage}
              onClick={() => void query.fetchNextPage()}
            >
              {query.isFetchingNextPage ? 'Загрузка...' : 'Загрузить еще'}
            </Button>
          ) : null}
        </>
      ) : null}
    </div>
  )
}
