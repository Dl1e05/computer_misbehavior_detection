import type { components } from '@/shared/api/schema.gen'

export type User = components['schemas']['UserOut']

export const ROLES = ['OPERATOR', 'HEAD_OF_SECURITY', 'ADMINISTRATOR'] as const
export type Role = (typeof ROLES)[number]

export const ROLE_LABEL = {
  OPERATOR: 'Оператор',
  HEAD_OF_SECURITY: 'Начальник охраны',
  ADMINISTRATOR: 'Администратор',
} as const satisfies Record<Role, string>
