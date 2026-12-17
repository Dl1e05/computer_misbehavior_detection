import { useSyncExternalStore } from 'react'
import type { IncidentType, Severity } from '@/entities/incident/model'

export interface IncidentAlert {
  id: string
  kind: 'created' | 'escalated'
  incidentId: string
  incidentType: IncidentType | null
  severity: Severity | null
  cameraId: string | null
}

// The feed keeps every incident, toasts are only the attention grabber
const MAX_VISIBLE = 3

const listeners = new Set<() => void>()
let alerts: readonly IncidentAlert[] = []

function subscribe(listener: () => void) {
  listeners.add(listener)
  return () => listeners.delete(listener)
}

function getAlerts() {
  return alerts
}

function setAlerts(next: readonly IncidentAlert[]) {
  alerts = next
  listeners.forEach((listener) => listener())
}

export function useAlerts(): readonly IncidentAlert[] {
  return useSyncExternalStore(subscribe, getAlerts, getAlerts)
}

export function pushAlert(alert: IncidentAlert): void {
  setAlerts([alert, ...alerts].slice(0, MAX_VISIBLE))
}

export function dismissAlert(id: string): void {
  if (alerts.some((alert) => alert.id === id)) {
    setAlerts(alerts.filter((alert) => alert.id !== id))
  }
}

export function clearAlerts(): void {
  if (alerts.length > 0) setAlerts([])
}
