import type { Action, IncidentStatus, IncidentType, Severity } from './model'

export const STATUS_LABEL = {
  SUSPECTED: 'Подозрение',
  NEW: 'Новый',
  IN_PROGRESS: 'В работе',
  CONFIRMED: 'Подтвержден',
  FALSE_ALARM: 'Ложная тревога',
  NOT_CONFIRMED: 'Не подтвержден',
  CLOSED: 'Закрыт',
} as const satisfies Record<IncidentStatus, string>

export const TYPE_LABEL = {
  zone_intrusion: 'Вход в запретную зону',
  fall: 'Падение',
  fight: 'Драка',
  fire: 'Пожар / задымление',
  object_taken: 'Кража вещи',
} as const satisfies Record<IncidentType, string>

// The backend is updated first: a type newer than this build is named generically, not left blank
const TYPE_LABELS = new Map<string, string>(Object.entries(TYPE_LABEL))

export function typeLabel(type: string): string {
  return TYPE_LABELS.get(type) ?? 'Инцидент'
}

export const SEVERITY_LABEL = {
  MEDIUM: 'средняя',
  HIGH: 'высокая',
  CRITICAL: 'критическая',
} as const satisfies Record<Severity, string>

export const ACTION_LABEL = {
  take_into_work: 'Взять в работу',
  confirm: 'Подтвердить',
  reject: 'Ложная тревога',
  close: 'Закрыть',
} as const satisfies Record<Action, string>
