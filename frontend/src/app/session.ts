import { useSyncExternalStore } from 'react'
import { ROLES, type Role, type User } from '@/entities/user/model'
import type { Permission } from '@/entities/user/permissions'
import { clearAlerts } from './alerts'
import { clearUserQueries } from './query-client'

export interface Session {
  token: string
  expiresAt: string
  user: User
}

const STORAGE_KEY = 'crimetor.session'
const MAX_TIMEOUT_MS = 2_147_000_000

let activeSession: Session | null = null
let expirationTimer: ReturnType<typeof setTimeout> | undefined
let sessionRevision = 0
const listeners = new Set<() => void>()

export function subscribeSession(listener: () => void) {
  listeners.add(listener)
  return () => listeners.delete(listener)
}

function getServerSession(): null {
  return null
}

function notifySessionChange() {
  sessionRevision += 1
  listeners.forEach((listener) => listener())
}

function isFuture(expiresAt: string): boolean {
  return Date.parse(expiresAt) > Date.now()
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function isRole(value: unknown): value is Role {
  return ROLES.some((role) => role === value)
}

function toSession(value: unknown): Session | null {
  if (!isRecord(value) || !isRecord(value.user)) return null
  const { token, expiresAt, user } = value
  const { id, login, role, permissions } = user

  if (typeof token !== 'string' || token === '') return null
  if (typeof expiresAt !== 'string' || !isFuture(expiresAt)) return null
  if (typeof id !== 'string' || typeof login !== 'string' || !isRole(role)) return null
  if (!Array.isArray(permissions) || !permissions.every((item) => typeof item === 'string')) {
    return null
  }

  return { token, expiresAt, user: { id, login, role, permissions: permissions as Permission[] } }
}

function storeSession(session: Session | null) {
  try {
    if (session) sessionStorage.setItem(STORAGE_KEY, JSON.stringify(session))
    else sessionStorage.removeItem(STORAGE_KEY)
  } catch {
    // Storage is unavailable or full: the session then lives in memory until the page reloads
  }
}

function loadStoredSession(): Session | null {
  let session: Session | null = null
  try {
    const raw = sessionStorage.getItem(STORAGE_KEY)
    if (raw !== null) session = toSession(JSON.parse(raw))
  } catch {
    // Unreadable storage or broken JSON is dropped below
  }
  if (!session) storeSession(null)
  return session
}

function sameUser(a: User, b: User): boolean {
  return (
    a.id === b.id &&
    a.login === b.login &&
    a.role === b.role &&
    a.permissions.length === b.permissions.length &&
    a.permissions.every((permission, index) => permission === b.permissions[index])
  )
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

export function getSessionRevision(): number {
  return sessionRevision
}

export function useSession(): Session | null {
  return useSyncExternalStore(subscribeSession, getSession, getServerSession)
}

export function getActiveSession(): Session | null {
  if (activeSession && !isFuture(activeSession.expiresAt)) clearSession()
  return activeSession
}

export function setSession(session: Session): boolean {
  if (!isFuture(session.expiresAt)) return false

  clearExpirationTimer()
  activeSession = session
  storeSession(session)
  clearUserQueries()
  clearAlerts()
  notifySessionChange()
  expireAtDeadline()
  return true
}

// The token guards against a late /auth/me answer landing on a newer login
export function refreshSessionUser(token: string, user: User): void {
  if (!activeSession || activeSession.token !== token || sameUser(activeSession.user, user)) return

  activeSession = { ...activeSession, user }
  storeSession(activeSession)
  clearUserQueries()
  clearAlerts()
  notifySessionChange()
}

export function clearSession(): void {
  storeSession(null)
  if (!activeSession) return
  clearExpirationTimer()
  activeSession = null
  clearUserQueries()
  notifySessionChange()
}

activeSession = loadStoredSession()
expireAtDeadline()
