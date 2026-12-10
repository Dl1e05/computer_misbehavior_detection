import { useQuery } from '@tanstack/react-query'
import { Link, useLocation } from '@tanstack/react-router'
import type { ReactNode } from 'react'
import type { components } from '@/shared/api/schema.gen'
import { parseFeedFilters } from '@/entities/incident/feed-filters'
import { formatIncidentTime } from '@/entities/incident/format'
import { SEVERITY_LABEL, TYPE_LABEL } from '@/entities/incident/labels'
import { apiClient } from '@/shared/api/client'
import { ApiResponseError, responseErrorMessage } from '@/shared/api/request-error'
import { ErrorState } from '@/shared/ui/error-state'
import { LoadingState } from '@/shared/ui/loading-state'
import { PageHeader } from '@/shared/ui/page-header'
import { Panel } from '@/shared/ui/panel'
import { SeverityIcon } from '@/shared/ui/severity-icon'
import { StatusBadge } from '@/shared/ui/status-badge'

type IncidentCard = components['schemas']['IncidentCard']

async function fetchIncident(incidentId: string, signal: AbortSignal): Promise<IncidentCard> {
  const result = await apiClient.GET('/api/v1/incidents/{incident_id}', {
    params: { path: { incident_id: incidentId } },
    signal,
  })
  if (!result.response.ok || result.data === undefined) {
    throw new ApiResponseError(result.response.status)
  }
  return result.data
}

function SummaryRow({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex flex-col gap-1.5 border-b border-line-faint py-4 last:border-b-0">
      <dt className="text-[12px] tracking-[.06em] text-secondary">{label}</dt>
      <dd className="m-0 text-[14px] leading-[1.45] text-ink">{children}</dd>
    </div>
  )
}

export function IncidentDetail({ incidentId }: { incidentId: string }) {
  const query = useQuery({
    queryKey: ['incidents', 'detail', incidentId],
    queryFn: ({ signal }) => fetchIncident(incidentId, signal),
  })
  const feedFilters = useLocation({ select: (location) => location.state.feedFilters })

  if (query.isPending) return <LoadingState label="Загрузка инцидента" />
  if (query.isError) {
    return (
      <ErrorState
        message={responseErrorMessage(query.error, 'Не удалось загрузить инцидент.')}
        onRetry={() => void query.refetch()}
      />
    )
  }

  const incident = query.data

  return (
    <div className="flex w-full max-w-[960px] flex-col gap-6">
      <Link
        to="/incidents"
        search={parseFeedFilters(feedFilters ?? {})}
        className="self-start text-[14px] text-secondary underline decoration-line underline-offset-4 hover:text-ink focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
      >
        К списку инцидентов
      </Link>

      <PageHeader
        eyebrow={`ИНЦИДЕНТ ${incident.id}`}
        title="Инцидент"
        subtitle={TYPE_LABEL[incident.incident_type]}
      />

      <Panel as="section" aria-label="Сводка инцидента" className="px-5 py-2 sm:px-7">
        <div className="flex flex-wrap items-center gap-3 border-b border-line-faint py-5">
          <SeverityIcon type={incident.incident_type} severity={incident.severity} />
          <span className="text-[13px] font-medium text-secondary">
            {SEVERITY_LABEL[incident.severity]}
          </span>
          <StatusBadge status={incident.status} size="md" />
        </div>

        <dl className="grid grid-cols-1 gap-x-10 sm:grid-cols-2">
          <SummaryRow label="Тип события">{TYPE_LABEL[incident.incident_type]}</SummaryRow>
          <SummaryRow label="Камера">
            {incident.camera.name} ({incident.camera.code})
          </SummaryRow>
          <SummaryRow label="Время события">
            <time dateTime={incident.occurred_at}>{formatIncidentTime(incident.occurred_at)}</time>
          </SummaryRow>
        </dl>
      </Panel>
    </div>
  )
}
