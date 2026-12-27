import {
  INCIDENT_STATUSES,
  INCIDENT_TYPES,
  SEVERITIES,
  type IncidentStatus,
  type IncidentType,
  type Severity,
} from '@/entities/incident/model'

const INCIDENT_MESSAGE_TYPES = [
  'suspicion.created',
  'suspicion.resolved',
  'incident.created',
  'incident.updated',
  'escalation.raised',
] as const
export type IncidentMessageType = (typeof INCIDENT_MESSAGE_TYPES)[number]

// Display fields are null when the backend sends a value this client does not know, the message still counts
export interface IncidentMessage {
  type: IncidentMessageType
  messageId: string
  incidentId: string
  status: IncidentStatus | null
  incidentType: IncidentType | null
  severity: Severity | null
  cameraId: string | null
  sound: boolean
}

export interface CameraStatusMessage {
  type: 'camera.status_changed'
  messageId: string
}

export interface AnalyticsStatusMessage {
  type: 'analytics.status_changed'
  messageId: string
}

// A signal without a name or a face: who it is comes over REST, where the backend checks and audits it
export interface IdentificationMessage {
  type: 'identification.updated'
  messageId: string
  incidentId: string
  participantId: string
  status: string | null
}

export type RealtimeMessage =
  IncidentMessage | CameraStatusMessage | AnalyticsStatusMessage | IdentificationMessage

export type ServerFrame =
  | { kind: 'ready' }
  | { kind: 'ping' }
  | { kind: 'resync'; sequence: number }
  // message is null for an unknown type or a malformed payload; its sequence number still counts
  | { kind: 'message'; sequence: number; message: RealtimeMessage | null }

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function nonEmptyString(value: unknown): string | null {
  return typeof value === 'string' && value !== '' ? value : null
}

function oneOf<T extends string>(values: readonly T[], value: unknown): T | null {
  return values.find((item) => item === value) ?? null
}

export function isIncidentMessage(message: RealtimeMessage): message is IncidentMessage {
  return INCIDENT_MESSAGE_TYPES.some((type) => type === message.type)
}

function parseMessage(type: string, payload: unknown): RealtimeMessage | null {
  if (!isRecord(payload)) return null
  const messageId = nonEmptyString(payload.message_id)
  if (messageId === null) return null

  const incidentType = oneOf(INCIDENT_MESSAGE_TYPES, type)
  if (incidentType !== null) {
    const incidentId = nonEmptyString(payload.incident_id)
    if (incidentId === null) return null
    return {
      type: incidentType,
      messageId,
      incidentId,
      status: oneOf(INCIDENT_STATUSES, payload.status),
      incidentType: oneOf(INCIDENT_TYPES, payload.incident_type),
      severity: oneOf(SEVERITIES, payload.severity),
      cameraId: nonEmptyString(payload.camera_id),
      sound: payload.sound === true,
    }
  }

  if (type === 'identification.updated') {
    const incidentId = nonEmptyString(payload.incident_id)
    const participantId = nonEmptyString(payload.participant_id)
    if (incidentId === null || participantId === null) return null
    return { type, messageId, incidentId, participantId, status: nonEmptyString(payload.status) }
  }

  if (type === 'camera.status_changed') return { type, messageId }
  if (type === 'analytics.status_changed') return { type, messageId }
  return null
}

export function parseFrame(data: unknown): ServerFrame | null {
  if (typeof data !== 'string') return null

  let value: unknown
  try {
    value = JSON.parse(data)
  } catch {
    return null
  }
  if (!isRecord(value) || typeof value.type !== 'string') return null

  if (value.type === 'ready') return { kind: 'ready' }
  if (value.type === 'ping') return { kind: 'ping' }

  const { sequence } = value
  if (typeof sequence !== 'number' || !Number.isSafeInteger(sequence) || sequence < 0) return null
  if (value.type === 'resync') return { kind: 'resync', sequence }
  return { kind: 'message', sequence, message: parseMessage(value.type, value.payload) }
}
