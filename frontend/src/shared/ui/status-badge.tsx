import clsx from 'clsx'
import type { IncidentStatus } from '@/entities/incident/model'
import { STATUS_LABEL } from '@/entities/incident/labels'
import { STATUS_STYLE } from '@/entities/incident/styles'

interface StatusBadgeProps {
  status: IncidentStatus
  size?: 'sm' | 'md'
}

export function StatusBadge({ status, size = 'sm' }: StatusBadgeProps) {
  const style = STATUS_STYLE[status]

  return (
    <span
      className={clsx(
        'inline-flex items-center gap-1.5 border text-[12px] leading-none font-medium whitespace-nowrap',
        size === 'sm' ? 'min-h-6 px-2' : 'min-h-[26px] px-2.5',
        style.badge,
      )}
    >
      <span aria-hidden="true" className={clsx('size-1.5 flex-none rounded-dot', style.dot)} />
      <span>{STATUS_LABEL[status]}</span>
    </span>
  )
}
