import type { components } from '@/shared/api/schema.gen'
import type { User } from './model'

export type Permission = components['schemas']['Permission']

// The list comes from the backend in UserOut and is a UI hint only: the server checks every request
export function can(user: Pick<User, 'permissions'>, ...anyOf: Permission[]): boolean {
  return anyOf.some((permission) => user.permissions.includes(permission))
}
