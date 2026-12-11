import { Link } from '@tanstack/react-router'
import clsx from 'clsx'
import { useEffect, useState } from 'react'
import { dismissAlert, useAlerts, type IncidentAlert } from '@/app/alerts'
import { SEVERITY_LABEL, TYPE_LABEL } from '@/entities/incident/labels'
import { SEVERITY_BOX_STYLE } from '@/entities/incident/styles'
import { useCameras } from '@/entities/camera/use-cameras'
import type { User } from '@/entities/user/model'
import { can } from '@/entities/user/permissions'
import { AlertTriangleIcon, CloseIcon } from '@/shared/ui/icons/icons'
import { IncidentTypeIcon } from '@/shared/ui/incident-type-icon'

const AUTO_DISMISS_MS = 12_000

const EYEBROW = {
  created: 'НОВЫЙ ИНЦИДЕНТ',
  escalated: 'ЭСКАЛАЦИЯ',
} as const satisfies Record<IncidentAlert['kind'], string>

function AlertToast({
  alert,
  cameraName,
}: {
  alert: IncidentAlert
  cameraName: string | undefined
}) {
  const [paused, setPaused] = useState(false)
  const { incidentType, severity } = alert

  // Reading or reaching for the toast keeps it on screen
  useEffect(() => {
    if (paused) return
    const timer = setTimeout(() => dismissAlert(alert.id), AUTO_DISMISS_MS)
    return () => clearTimeout(timer)
  }, [alert.id, paused])

  const details = [
    severity ? `Серьезность: ${SEVERITY_LABEL[severity]}` : null,
    cameraName ? `Камера: ${cameraName}` : null,
  ]
    .filter(Boolean)
    .join('. ')

  return (
    <article
      onMouseEnter={() => setPaused(true)}
      onMouseLeave={() => setPaused(false)}
      onFocus={() => setPaused(true)}
      onBlur={() => setPaused(false)}
      className="pointer-events-auto flex items-start gap-3 border border-accent-line bg-raised p-4"
    >
      <span
        aria-hidden="true"
        className={clsx(
          'flex size-10 flex-none items-center justify-center border',
          severity ? SEVERITY_BOX_STYLE[severity] : 'border-field text-nav',
        )}
      >
        {incidentType ? <IncidentTypeIcon type={incidentType} size={20} /> : <AlertTriangleIcon />}
      </span>

      <div className="flex min-w-0 flex-1 flex-col gap-1.5">
        <p className="text-[11px] tracking-[.14em] text-accent-soft">{EYEBROW[alert.kind]}</p>
        <p className="text-[15px] leading-[1.35] font-semibold text-ink">
          {incidentType ? TYPE_LABEL[incidentType] : 'Инцидент'}
        </p>
        {details ? <p className="text-[13px] leading-[1.4] text-secondary">{details}</p> : null}
        <Link
          to="/incidents/$incidentId"
          params={{ incidentId: alert.incidentId }}
          onClick={() => dismissAlert(alert.id)}
          className="mt-1 self-start text-[13px] font-medium text-ink underline decoration-accent-line underline-offset-4 hover:text-accent-soft"
        >
          Открыть инцидент
        </Link>
      </div>

      <button
        type="button"
        aria-label="Закрыть оповещение"
        onClick={() => dismissAlert(alert.id)}
        className="flex size-8 flex-none cursor-pointer items-center justify-center text-secondary hover:text-ink"
      >
        <CloseIcon />
      </button>
    </article>
  )
}

export function AlertToasts({ user }: { user: User }) {
  const alerts = useAlerts()
  const cameras = useCameras(can(user, 'cameras.view'))

  return (
    <div
      aria-live="assertive"
      aria-atomic="false"
      className="pointer-events-none fixed top-20 right-4 z-50 flex w-[min(24rem,calc(100vw-2rem))] flex-col gap-2"
    >
      {alerts.map((alert) => (
        <AlertToast
          key={alert.id}
          alert={alert}
          cameraName={cameras.data?.find((camera) => camera.id === alert.cameraId)?.name}
        />
      ))}
    </div>
  )
}
