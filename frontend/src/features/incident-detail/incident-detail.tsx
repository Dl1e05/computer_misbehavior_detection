import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Link, useLocation } from '@tanstack/react-router'
import { useState, type FormEvent, type ReactNode } from 'react'
import type { components } from '@/shared/api/schema.gen'
import {
  getActiveSession,
  getSession,
  getSessionRevision,
  useSession,
  type Session,
} from '@/app/session'
import { parseFeedFilters } from '@/entities/incident/feed-filters'
import { formatIncidentTime } from '@/entities/incident/format'
import { ACTION_LABEL, SEVERITY_LABEL, TYPE_LABEL } from '@/entities/incident/labels'
import { can } from '@/entities/user/permissions'
import { apiClient } from '@/shared/api/client'
import {
  ApiResponseError,
  isResponseStatus,
  responseErrorMessage,
} from '@/shared/api/request-error'
import { Button } from '@/shared/ui/button'
import { ErrorState } from '@/shared/ui/error-state'
import { LoadingState } from '@/shared/ui/loading-state'
import { PageHeader } from '@/shared/ui/page-header'
import { Panel } from '@/shared/ui/panel'
import { SeverityIcon } from '@/shared/ui/severity-icon'
import { StatusBadge } from '@/shared/ui/status-badge'
import { ClipPlayer } from './clip-player'
import { ParticipantIdentity } from './participant-identity'

type IncidentCard = components['schemas']['IncidentCard']
type IncidentAction = 'take_into_work' | 'confirm' | 'reject'

const MAX_ACTION_TEXT = 4000

const CLIP_STATE_LABEL = {
  pending: 'Готовится',
  available: 'Доступен',
  unavailable: 'Недоступен',
  deleted: 'Удален по сроку хранения',
  not_required: 'Не требуется',
} as const satisfies Record<IncidentCard['clip_state'], string>

const CLIP_RECORD_STATE_LABEL = {
  pending: 'Готовится',
  available: 'Доступен',
  unavailable: 'Недоступен',
  error: 'Ошибка',
  deleted: 'Удален по сроку хранения',
} as const satisfies Record<components['schemas']['ClipRecordState'], string>

const TIMER_LABEL = {
  SUSPICION_TIMEOUT: 'Ожидание подтверждения',
  ESCALATION: 'Эскалация',
} as const satisfies Record<components['schemas']['TimerKind'], string>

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

async function performIncidentAction(
  incident: IncidentCard,
  action: IncidentAction,
  text?: string,
): Promise<IncidentCard> {
  const params = { path: { incident_id: incident.id } }
  let result

  if (action === 'take_into_work') {
    result = await apiClient.POST('/api/v1/incidents/{incident_id}/take', {
      params,
      body: { expected_status: incident.status },
    })
  } else if (action === 'confirm') {
    result = await apiClient.POST('/api/v1/incidents/{incident_id}/confirm', {
      params,
      body: { expected_status: incident.status, note: text || null },
    })
  } else {
    result = await apiClient.POST('/api/v1/incidents/{incident_id}/reject', {
      params,
      body: { expected_status: incident.status, reason: text ?? '' },
    })
  }

  if (!result.response.ok || result.data === undefined) {
    throw new ApiResponseError(result.response.status, result.error)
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

interface IncidentActionControlsProps {
  incident: IncidentCard
  resetKey: number
  isPending: boolean
  pendingAction: IncidentAction | undefined
  error: string | undefined
  onTake: () => void
  onDecision: (action: 'confirm' | 'reject', text?: string) => void
  onClearError: () => void
}

interface IncidentDecisionFormProps {
  action: 'confirm' | 'reject'
  isPending: boolean
  onSubmit: (action: 'confirm' | 'reject', text?: string) => void
  onClearError: () => void
}

function IncidentDecisionForm({
  action,
  isPending,
  onSubmit,
  onClearError,
}: IncidentDecisionFormProps) {
  const [open, setOpen] = useState(false)
  const [text, setText] = useState('')

  const submit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    if (isPending || (action === 'reject' && text.trim() === '')) return
    onSubmit(action, text.trim() || undefined)
  }

  return (
    <div className="flex flex-col items-start gap-3">
      <Button
        variant="secondary"
        disabled={isPending}
        onClick={() => {
          setOpen(true)
          setText('')
          onClearError()
        }}
      >
        {ACTION_LABEL[action]}
      </Button>
      {open ? (
        <form
          onSubmit={submit}
          className="flex w-full flex-col items-start gap-3 border-t border-line-faint pt-4"
        >
          <label htmlFor={`incident-${action}-text`} className="text-[13px] text-secondary">
            {action === 'confirm' ? 'Комментарий (необязательно)' : 'Причина ложной тревоги'}
          </label>
          <textarea
            id={`incident-${action}-text`}
            value={text}
            onChange={(event) => setText(event.target.value)}
            maxLength={MAX_ACTION_TEXT}
            required={action === 'reject'}
            rows={3}
            className="min-h-24 w-full resize-y border border-field bg-bg px-3 py-2 text-[14px] text-ink focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
          />
          {action === 'reject' ? (
            <span className="text-[12px] text-secondary">
              Укажите причину, не более 4000 символов.
            </span>
          ) : null}
          <div className="flex flex-wrap gap-3">
            <Button
              disabled={isPending || (action === 'reject' && text.trim().length === 0)}
              type="submit"
            >
              {isPending ? 'Сохранение...' : ACTION_LABEL[action]}
            </Button>
            <Button
              variant="secondary"
              disabled={isPending}
              onClick={() => {
                setOpen(false)
                setText('')
              }}
            >
              Отмена
            </Button>
          </div>
        </form>
      ) : null}
    </div>
  )
}

function IncidentActionControls({
  incident,
  resetKey,
  isPending,
  pendingAction,
  error,
  onTake,
  onDecision,
  onClearError,
}: IncidentActionControlsProps) {
  const hasActions = incident.allowed_actions.some((action) => action !== 'close')

  if (!hasActions && !error) return null

  return (
    <Panel
      as="section"
      aria-label="Действия с инцидентом"
      className="flex flex-col gap-4 p-5 sm:p-7"
    >
      <h2 className="text-[16px] font-semibold">Действия</h2>
      {error ? (
        <p
          role="alert"
          className="border border-accent-line bg-accent-tint px-4 py-3 text-[14px] text-ink"
        >
          {error}
        </p>
      ) : null}
      {hasActions ? (
        <div className="flex flex-wrap gap-3">
          {incident.allowed_actions.includes('take_into_work') ? (
            <Button disabled={isPending} onClick={onTake}>
              {isPending && pendingAction === 'take_into_work'
                ? 'Сохранение...'
                : ACTION_LABEL.take_into_work}
            </Button>
          ) : null}
          {incident.allowed_actions.includes('confirm') ? (
            <IncidentDecisionForm
              key={`confirm-${resetKey}`}
              action="confirm"
              isPending={isPending}
              onSubmit={onDecision}
              onClearError={onClearError}
            />
          ) : null}
          {incident.allowed_actions.includes('reject') ? (
            <IncidentDecisionForm
              key={`reject-${resetKey}`}
              action="reject"
              isPending={isPending}
              onSubmit={onDecision}
              onClearError={onClearError}
            />
          ) : null}
        </div>
      ) : null}
    </Panel>
  )
}

export function IncidentDetail({ incidentId }: { incidentId: string }) {
  const queryClient = useQueryClient()
  const detailKey = ['incidents', 'detail', incidentId]
  const [actionError, setActionError] = useState<{ session: Session; message: string }>()
  const [actionSuccessRevision, setActionSuccessRevision] = useState(0)
  const session = useSession()
  const sessionRevision = getSessionRevision()

  const query = useQuery({
    queryKey: detailKey,
    queryFn: ({ signal }) => fetchIncident(incidentId, signal),
  })
  const actionMutation = useMutation({
    mutationFn: ({
      incident,
      action,
      text,
    }: {
      session: Session
      incident: IncidentCard
      action: IncidentAction
      text?: string
    }) => performIncidentAction(incident, action, text),
    onSuccess: (updated, variables) => {
      if (getSession() !== variables.session) return
      const cached = queryClient.getQueryData<IncidentCard>(detailKey)
      if (!cached || cached.version <= updated.version) {
        queryClient.setQueryData(detailKey, updated)
      }
      void queryClient.invalidateQueries({ queryKey: ['incidents'] })
      setActionError(undefined)
      setActionSuccessRevision((revision) => revision + 1)
    },
    onError: (error, variables) => {
      if (getSession() !== variables.session) return
      setActionError({
        session: variables.session,
        message: isResponseStatus(error, 409)
          ? 'Действие не применено: статус инцидента изменился. Обновите карточку и проверьте доступные действия.'
          : responseErrorMessage(error, 'Не удалось изменить статус инцидента.'),
      })
      void queryClient.invalidateQueries({ queryKey: detailKey, exact: true })
    },
  })
  const submitAction = (incident: IncidentCard, action: IncidentAction, text?: string) => {
    const session = getActiveSession()
    if (!session || !incident.allowed_actions.includes(action)) return
    setActionError(undefined)
    actionMutation.mutate({ session, incident, action, text })
  }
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
  const visibleActionError = actionError?.session === session ? actionError.message : undefined
  const statusTimeline: { label: string; at: string }[] = []
  if (incident.in_progress_at)
    statusTimeline.push({ label: 'Взято в работу', at: incident.in_progress_at })
  if (incident.confirmed_at)
    statusTimeline.push({ label: 'Подтверждено', at: incident.confirmed_at })
  if (incident.rejected_at)
    statusTimeline.push({ label: 'Отмечено как ложная тревога', at: incident.rejected_at })
  if (incident.closed_at) statusTimeline.push({ label: 'Закрыто', at: incident.closed_at })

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
          <SummaryRow label="Зона">{incident.zone?.name ?? 'Не указана'}</SummaryRow>
          <SummaryRow label="Уверенность модели">
            {incident.confidence === null
              ? 'Нет данных'
              : `${Math.round(incident.confidence * 100)}%`}
          </SummaryRow>
          <SummaryRow label="Видеофрагмент">{CLIP_STATE_LABEL[incident.clip_state]}</SummaryRow>
          <SummaryRow label="Участники">{incident.participants.length}</SummaryRow>
        </dl>
      </Panel>

      {statusTimeline.length > 0 ? (
        <Panel
          as="section"
          aria-label="История статусов"
          className="flex flex-col gap-4 p-5 sm:p-7"
        >
          <h2 className="text-[16px] font-semibold">Ход рассмотрения</h2>
          <ol className="flex flex-col gap-2">
            {statusTimeline.map((entry) => (
              <li
                key={`${entry.label}-${entry.at}`}
                className="flex flex-wrap justify-between gap-2 border-b border-line-faint py-2 text-[14px]"
              >
                <span>{entry.label}</span>
                <time dateTime={entry.at} className="text-secondary">
                  {formatIncidentTime(entry.at)}
                </time>
              </li>
            ))}
          </ol>
        </Panel>
      ) : null}

      {incident.clip ? (
        <Panel as="section" aria-label="Видеофрагмент инцидента" className="px-5 py-2 sm:px-7">
          <h2 className="border-b border-line-faint py-5 text-[16px] font-semibold">
            Видеофрагмент
          </h2>
          <dl className="grid grid-cols-1 gap-x-10 sm:grid-cols-2">
            <SummaryRow label="Состояние">
              {CLIP_RECORD_STATE_LABEL[incident.clip.state]}
            </SummaryRow>
            <SummaryRow label="Начало">
              <time dateTime={incident.clip.start_at}>
                {formatIncidentTime(incident.clip.start_at)}
              </time>
            </SummaryRow>
            <SummaryRow label="Конец">
              <time dateTime={incident.clip.end_at}>
                {formatIncidentTime(incident.clip.end_at)}
              </time>
            </SummaryRow>
          </dl>
          {incident.clip.state === 'available' && session && can(session.user, 'archive.view') ? (
            <ClipPlayer incidentId={incident.id} />
          ) : null}
        </Panel>
      ) : null}

      {incident.participants.length > 0 ? (
        <Panel
          as="section"
          aria-label="Участники инцидента"
          className="flex flex-col gap-4 p-5 sm:p-7"
        >
          <h2 className="text-[16px] font-semibold">Участники</h2>
          <ul className="flex flex-col gap-2">
            {incident.participants.map((participant) => (
              <li
                key={participant.id}
                className="flex flex-wrap justify-between gap-2 border-b border-line-faint py-2 text-[14px]"
              >
                <span className="flex flex-col gap-1">
                  {participant.identification_status &&
                  session &&
                  can(session.user, 'identification.candidate.view') ? (
                    <ParticipantIdentity
                      incidentId={incident.id}
                      participantId={participant.id}
                      status={participant.identification_status}
                    />
                  ) : null}
                  <span>Трек {participant.track_id}</span>
                </span>
                <span className="text-secondary">
                  Уверенность: {Math.round(participant.confidence * 100)}%
                </span>
              </li>
            ))}
          </ul>
        </Panel>
      ) : null}

      {incident.timers.length > 0 ? (
        <Panel
          as="section"
          aria-label="Таймеры инцидента"
          className="flex flex-col gap-4 p-5 sm:p-7"
        >
          <h2 className="text-[16px] font-semibold">Ожидающие таймеры</h2>
          <ul className="flex flex-col gap-2">
            {incident.timers.map((timer) => (
              <li
                key={`${timer.kind}-${timer.deadline_at}`}
                className="flex flex-wrap justify-between gap-2 border-b border-line-faint py-2 text-[14px]"
              >
                <span>{TIMER_LABEL[timer.kind]}</span>
                <time dateTime={timer.deadline_at} className="text-secondary">
                  {formatIncidentTime(timer.deadline_at)}
                </time>
              </li>
            ))}
          </ul>
        </Panel>
      ) : null}

      {incident.decision_note || incident.measures ? (
        <Panel as="section" aria-label="Решение по инциденту" className="px-5 py-2 sm:px-7">
          <h2 className="border-b border-line-faint py-5 text-[16px] font-semibold">Решение</h2>
          <dl className="grid grid-cols-1 gap-x-10 sm:grid-cols-2">
            {incident.decision_note ? (
              <SummaryRow label="Комментарий">{incident.decision_note}</SummaryRow>
            ) : null}
            {incident.measures ? (
              <SummaryRow label="Принятые меры">{incident.measures}</SummaryRow>
            ) : null}
          </dl>
        </Panel>
      ) : null}

      <IncidentActionControls
        key={[incident.id, sessionRevision].join(':')}
        incident={incident}
        resetKey={actionSuccessRevision}
        isPending={actionMutation.isPending}
        pendingAction={actionMutation.variables?.action}
        error={visibleActionError}
        onTake={() => submitAction(incident, 'take_into_work')}
        onDecision={(action, text) => submitAction(incident, action, text)}
        onClearError={() => setActionError(undefined)}
      />
    </div>
  )
}
