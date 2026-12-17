import { redirect, type ParsedLocation } from '@tanstack/react-router'
import type { User } from '@/entities/user/model'
import { can, type Permission } from '@/entities/user/permissions'
import { getActiveSession } from './session'

type AccessRule = (user: User) => boolean

const needs =
  (...anyOf: Permission[]): AccessRule =>
  (user) =>
    can(user, ...anyOf)

// Users have no backend permission yet, so that section follows the role; every role gets status messages
const ROUTE_ACCESS = {
  '/': needs('incidents.view'),
  '/incidents': needs('incidents.view'),
  '/map': needs('incidents.view'),
  '/statistics': needs('incidents.view'),
  '/cameras': needs('cameras.view'),
  '/admin/cameras': (user) => user.role === 'ADMINISTRATOR' && can(user, 'cameras.manage'),
  '/admin/escalations': needs('escalations.view'),
  '/admin/users': (user) => user.role === 'ADMINISTRATOR',
  '/system': needs('health.view.incidents', 'health.view.system'),
  '/notifications': () => true,
} as const satisfies Record<string, AccessRule>

export type AppPath = keyof typeof ROUTE_ACCESS

// The first allowed page is where login and forbidden routes lead. /notifications always matches
const HOME_ORDER = [
  '/',
  '/cameras',
  '/system',
  '/notifications',
] as const satisfies readonly AppPath[]

export function canOpen(user: User, path: AppPath): boolean {
  return ROUTE_ACCESS[path](user)
}

export function homePath(user: User): AppPath {
  return HOME_ORDER.find((path) => canOpen(user, path)) ?? '/notifications'
}

function redirectToLogin(location: ParsedLocation) {
  return redirect({
    to: '/login',
    search: { returnTo: location.pathname === '/' ? undefined : location.href },
    replace: true,
  })
}

export function requireSession({ location }: { location: ParsedLocation }): void {
  if (!getActiveSession()) throw redirectToLogin(location)
}

export function requireAccess(path: AppPath) {
  return ({ location }: { location: ParsedLocation }): void => {
    const user = getActiveSession()?.user
    if (!user) throw redirectToLogin(location)
    if (!canOpen(user, path)) throw redirect({ to: homePath(user), replace: true })
  }
}
