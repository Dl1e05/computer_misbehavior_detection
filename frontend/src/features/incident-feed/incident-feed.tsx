import { Link } from '@tanstack/react-router'
import type { components } from '@/shared/api/schema.gen'
import { useSession } from '@/app/session'
import {
  defaultStatuses,
  hasActiveFilters,
  isRangeInverted,
  type FeedFilters,
} from '@/entities/incident/feed-filters'
import { formatIncidentTime } from '@/entities/incident/format'
import { SEVERITY_LABEL, TYPE_LABEL } from '@/entities/incident/labels'
import { isResponseStatus, responseErrorMessage } from '@/shared/api/request-error'
import { Button } from '@/shared/ui/button'
import { EmptyState } from '@/shared/ui/empty-state'
import { ErrorState } from '@/shared/ui/error-state'
import { PageHeader } from '@/shared/ui/page-header'
import { SeverityIcon } from '@/shared/ui/severity-icon'
import { StatusBadge } from '@/shared/ui/status-badge'
import { CameraIcon } from '@/shared/ui/icons/icons'
import { LoadingState } from '@/shared/ui/loading-state'
import { IncidentFeedFilters } from './incident-feed-filters'
import { useIncidentFeed } from './use-incident-feed'

type IncidentSummary = components['schemas']['IncidentSummary']

function IncidentLink({ incident, filters }: { incident: IncidentSummary; filters: FeedFilters }) {
  const occurredAt = formatIncidentTime(incident.occurred_at)

  return (
    <Link
      to="/incidents/$incidentId"
      params={{ incidentId: incident.id }}
      state={{ feedFilters: filters }}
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

function NoAccess() {
  return (
    <div role="alert">
      <EmptyState
        title="Нет доступа"
        description="У вашей учетной записи нет прав на просмотр инцидентов. Обратитесь к администратору."
      />
    </div>
  )
}

interface FeedResultsProps {
  feed: ReturnType<typeof useIncidentFeed>
  filters: FeedFilters
  onReset: () => void
}

function FeedResults({ feed, filters, onReset }: FeedResultsProps) {
  const { query, items, loadMore, restarted } = feed

  if (query.isPending) {
    return (
      <LoadingState
        label={
          query.fetchStatus === 'paused'
            ? 'Нет подключения к сети. Загрузка продолжится после восстановления связи.'
            : 'Загрузка инцидентов'
        }
      />
    )
  }

  if (query.data === undefined) {
    return (
      <ErrorState
        message={responseErrorMessage(query.error, 'Не удалось загрузить инциденты.')}
        onRetry={() => void query.refetch()}
      />
    )
  }

  return (
    <>
      {restarted ? (
        <p role="status" className="text-[13px] text-secondary">
          Ссылка на следующую страницу устарела, список загружен заново.
        </p>
      ) : null}

      {query.isRefetchError ? (
        <ErrorState
          message={responseErrorMessage(query.error, 'Не удалось обновить список.')}
          onRetry={() => void query.refetch()}
        />
      ) : null}

      {items.length === 0 ? (
        hasActiveFilters(filters) ? (
          <EmptyState
            title="По выбранным фильтрам ничего не найдено"
            description="Измените условия или сбросьте фильтры, чтобы увидеть все инциденты."
            action={
              <Button variant="secondary" onClick={onReset}>
                Сбросить фильтры
              </Button>
            }
          />
        ) : (
          <EmptyState
            title="Инцидентов пока нет"
            description="Новые события появятся здесь после обработки системой."
          />
        )
      ) : (
        <>
          <p role="status" className="text-[13px] text-secondary">
            Показано: {items.length}
            {query.hasNextPage ? ', есть еще' : ''}
          </p>
          <ul aria-label="Список инцидентов" className="flex flex-col gap-3">
            {items.map((incident) => (
              <li key={incident.id}>
                <IncidentLink incident={incident} filters={filters} />
              </li>
            ))}
          </ul>
        </>
      )}

      {query.isFetchNextPageError ? (
        <ErrorState
          message={responseErrorMessage(query.error, 'Не удалось загрузить следующую страницу.')}
          onRetry={() => void loadMore()}
        />
      ) : query.hasNextPage ? (
        <Button
          variant="secondary"
          className="self-start"
          disabled={query.isFetchingNextPage}
          onClick={() => void loadMore()}
        >
          {query.isFetchingNextPage ? 'Загрузка...' : 'Загрузить еще'}
        </Button>
      ) : null}
    </>
  )
}

interface IncidentFeedProps {
  filters: FeedFilters
  onFiltersChange: (patch: FeedFilters) => void
  onReset: () => void
}

export function IncidentFeed({ filters, onFiltersChange, onReset }: IncidentFeedProps) {
  const rangeInvalid = isRangeInverted(filters)
  const feed = useIncidentFeed(filters, !rangeInvalid)
  const session = useSession()
  const hidesUnconfirmed =
    filters.status === undefined && defaultStatuses(session?.user) !== undefined

  return (
    <div className="flex w-full max-w-[1296px] flex-col gap-8">
      <PageHeader
        eyebrow="ЖУРНАЛ"
        title="Инциденты"
        subtitle={
          filters.sort === 'severity'
            ? 'Сначала более высокая важность, затем более новые события.'
            : 'Сначала более новые события.'
        }
      />

      {isResponseStatus(feed.query.error, 403) ? (
        <NoAccess />
      ) : (
        <>
          <IncidentFeedFilters
            filters={filters}
            rangeInvalid={rangeInvalid}
            onChange={onFiltersChange}
            onReset={onReset}
          />
          {hidesUnconfirmed ? (
            <p className="text-[13px] text-secondary">
              Неподтвержденные подозрения скрыты. Чтобы увидеть их, выберите статус в фильтре.
            </p>
          ) : null}
          {rangeInvalid ? null : <FeedResults feed={feed} filters={filters} onReset={onReset} />}
        </>
      )}
    </div>
  )
}
