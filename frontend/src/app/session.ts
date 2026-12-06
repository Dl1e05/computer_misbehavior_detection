import { useSyncExternalStore } from 'react'
import type { components } from '@/shared/api/schema.gen'
import { queryClient } from './query-client'

export interface Session {
  token: string
  expiresAt: string
  user: components['schemas']['UserOut']
}

const MAX_TIMEOUT_MS = 2_147_000_000

let activeSession: Session | null = null
let expirationTimer: ReturnType<typeof setTimeout> | undefined
const listeners = new Set<() => void>()

function subscribeSession(listener: () => void) {
  listeners.add(listener)
  return () => listeners.delete(listener)
}

function getServerSession(): null {
  return null
}

function notifySessionChange() {
  listeners.forEach((listener) => listener())
}

function clearIncidentQueries() {
  void queryClient.cancelQueries({ queryKey: ['incidents'] })
  queryClient.removeQueries({ queryKey: ['incidents'] })
}

function clearExpirationTimer() {
  if (expirationTimer !== undefined) clearTimeout(expirationTimer)
  expirationTimer = undefined
}

function expireAtDeadline() {
  if (!activeSession) return
  const remaining = Date.parse(activeSession.expiresAt) - Date.now()
  if (remaining <= 0) {
    clearSession()
    return
  }
  expirationTimer = setTimeout(expireAtDeadline, Math.min(remaining, MAX_TIMEOUT_MS))
}

export function getSession(): Session | null {
  return activeSession
}

export function useSession(): Session | null {
  return useSyncExternalStore(subscribeSession, getSession, getServerSession)
}

export function hasActiveSession(): boolean {
  if (!activeSession) return false
  if (Date.parse(activeSession.expiresAt) > Date.now()) return true
  clearSession()
  return false
}

export function setSession(session: Session): boolean {
  if (
    !Number.isFinite(Date.parse(session.expiresAt)) ||
    Date.parse(session.expiresAt) <= Date.now()
  ) {
    return false
  }

  clearExpirationTimer()
  activeSession = session
  clearIncidentQueries()
  notifySessionChange()
  expireAtDeadline()
  return true
}

export function clearSession(): void {
  if (!activeSession) return
  clearExpirationTimer()
  activeSession = null
  clearIncidentQueries()
  notifySessionChange()
}
