import { INCIDENT_STATUSES, INCIDENT_TYPES, type IncidentStatus, type IncidentType } from './model'

// Keys are the backend query params of GET /api/v1/incidents and the URL params of the journal
export type FeedFilters = {
  status?: IncidentStatus[]
  incident_type?: IncidentType[]
  camera_id?: string
  from?: string
  to?: string
}

const UUID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i
const ISO_DATE_PREFIX = /^\d{4}-\d{2}-\d{2}(T|$)/

// Known values only, in the canonical order, so equal filters always give the same URL and cache key
function pickKnown<T extends string>(known: readonly T[], value: unknown): T[] | undefined {
  const items: unknown[] = Array.isArray(value) ? value : [value]
  const picked = known.filter((item) => items.includes(item))
  return picked.length > 0 ? picked : undefined
}

function pickCamera(value: unknown): string | undefined {
  return typeof value === 'string' && UUID_PATTERN.test(value) ? value.toLowerCase() : undefined
}

// The backend wants timezone-aware datetimes, so any parsable value becomes a UTC instant
function pickInstant(value: unknown): string | undefined {
  if (typeof value !== 'string' || !ISO_DATE_PREFIX.test(value)) return undefined
  const time = Date.parse(value)
  return Number.isNaN(time) ? undefined : new Date(time).toISOString()
}

// The URL is untrusted input: anything unknown is dropped instead of reaching the API
export function parseFeedFilters(search: Record<string, unknown>): FeedFilters {
  return {
    status: pickKnown(INCIDENT_STATUSES, search.status),
    incident_type: pickKnown(INCIDENT_TYPES, search.incident_type),
    camera_id: pickCamera(search.camera_id),
    from: pickInstant(search.from),
    to: pickInstant(search.to),
  }
}

export function hasActiveFilters(filters: FeedFilters): boolean {
  return Object.values(filters).some((value) => value !== undefined)
}

export function isRangeInverted({ from, to }: FeedFilters): boolean {
  return from !== undefined && to !== undefined && Date.parse(from) > Date.parse(to)
}
