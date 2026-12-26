export const INCIDENT_STATUSES = [
  'SUSPECTED',
  'NEW',
  'IN_PROGRESS',
  'CONFIRMED',
  'FALSE_ALARM',
  'NOT_CONFIRMED',
  'CLOSED',
] as const
export type IncidentStatus = (typeof INCIDENT_STATUSES)[number]

export const INCIDENT_TYPES = ['zone_intrusion', 'fall', 'fight', 'fire', 'object_taken'] as const
export type IncidentType = (typeof INCIDENT_TYPES)[number]

export const SEVERITIES = ['MEDIUM', 'HIGH', 'CRITICAL'] as const
export type Severity = (typeof SEVERITIES)[number]

export const ACTIONS = ['take_into_work', 'confirm', 'reject', 'close'] as const
export type Action = (typeof ACTIONS)[number]
