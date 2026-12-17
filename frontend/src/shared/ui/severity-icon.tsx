import clsx from 'clsx'
import type { IncidentType, Severity } from '@/entities/incident/model'
import { SEVERITY_LABEL } from '@/entities/incident/labels'
import { SEVERITY_BOX_STYLE } from '@/entities/incident/styles'
import { IncidentTypeIcon } from './incident-type-icon'
import { VisuallyHidden } from './visually-hidden'

interface SeverityIconProps {
  type: IncidentType
  severity: Severity
}

export function SeverityIcon({ type, severity }: SeverityIconProps) {
  return (
    <span
      className={clsx(
        'relative flex size-10 flex-none items-center justify-center border',
        SEVERITY_BOX_STYLE[severity],
      )}
    >
      <IncidentTypeIcon type={type} size={20} />
      <VisuallyHidden>Серьезность: {SEVERITY_LABEL[severity]}</VisuallyHidden>
    </span>
  )
}
