import type { IncidentStatus, Severity } from './model'

interface StatusStyle {
  badge: string
  dot: string
}

export const STATUS_STYLE = {
  SUSPECTED: { badge: 'border-amber-line bg-transparent text-amber', dot: 'bg-amber' },
  NEW: { badge: 'border-accent-line bg-accent-tint text-accent-soft', dot: 'bg-accent' },
  IN_PROGRESS: { badge: 'border-blue-line bg-blue-tint text-blue', dot: 'bg-blue' },
  CONFIRMED: { badge: 'border-accent-line bg-transparent text-ink', dot: 'bg-accent' },
  FALSE_ALARM: { badge: 'border-field bg-transparent text-nav', dot: 'bg-muted' },
  NOT_CONFIRMED: { badge: 'border-field bg-transparent text-nav', dot: 'bg-muted' },
  CLOSED: { badge: 'border-field bg-transparent text-green', dot: 'bg-green' },
} as const satisfies Record<IncidentStatus, StatusStyle>

export const SEVERITY_BOX_STYLE = {
  MEDIUM: 'border-field bg-transparent text-nav',
  HIGH: 'border-amber-line bg-amber-tint text-amber',
  CRITICAL: 'border-accent-line bg-accent-tint text-accent-soft',
} as const satisfies Record<Severity, string>
