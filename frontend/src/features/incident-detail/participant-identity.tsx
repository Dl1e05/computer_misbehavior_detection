import { useQuery } from '@tanstack/react-query'
import { identityKeys } from '@/entities/incident/identity-keys'
import { apiClient } from '@/shared/api/client'
import { ApiResponseError } from '@/shared/api/request-error'
import type { components } from '@/shared/api/schema.gen'

type IdentificationStatus = components['schemas']['IdentificationStatus']

const STATUS_TEXT = {
  pending: 'Ищем по базе лиц',
  candidate_presented: 'Похож по базе лиц, личность не подтверждена',
  no_match: 'Нет в базе лиц',
  ambiguous: 'Похож сразу на нескольких, имя не показано',
  no_usable_face: 'Лицо не видно',
  model_version_mismatch: 'База лиц собрана другой моделью',
  database_unavailable: 'База лиц недоступна',
  confirmed: 'Личность подтверждена',
  rejected: 'Кандидат отклонён',
} as const satisfies Record<IdentificationStatus, string>

interface ParticipantIdentityProps {
  incidentId: string
  participantId: string
  status: IdentificationStatus
}

// Every request for a name is audited by the backend, so it is sent only when there is a name
export function ParticipantIdentity({
  incidentId,
  participantId,
  status,
}: ParticipantIdentityProps) {
  const named = status === 'candidate_presented' || status === 'confirmed'
  const query = useQuery({
    queryKey: identityKeys.shown(incidentId, participantId, status),
    enabled: named,
    staleTime: Infinity,
    queryFn: async ({ signal }) => {
      const { data, response } = await apiClient.GET(
        '/api/v1/incidents/{incident_id}/participants/{participant_id}/identification',
        {
          params: { path: { incident_id: incidentId, participant_id: participantId } },
          signal,
        },
      )
      if (!response.ok || data === undefined) throw new ApiResponseError(response.status)
      return data
    },
  })
  const candidate = named ? query.data?.candidate : null
  const label = candidate && !candidate.withdrawn ? candidate.display_label : null

  return (
    <span className="flex flex-col gap-0.5">
      {label ? <span className="text-[16px] font-semibold text-ink">{label}</span> : null}
      <span className="text-[13px] text-secondary">
        {candidate?.withdrawn
          ? 'Согласие отозвано, имя не показано'
          : named && query.isError
            ? 'Не удалось загрузить имя'
            : STATUS_TEXT[status]}
      </span>
    </span>
  )
}
