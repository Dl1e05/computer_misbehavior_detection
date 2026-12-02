import type { Role } from '@/entities/user/model'

interface SessionPlaceholder {
  user: {
    name: string
    initials: string
    role: Role
    shift: string
  }
  activeIncidentsCount: number
  unreadNotificationsCount: number
}

// Temporary stand-in until the auth and incidents APIs exist
export const SESSION_PLACEHOLDER: SessionPlaceholder = {
  user: { name: 'А. Ким', initials: 'АК', role: 'OPERATOR', shift: 'смена до 20:00' },
  activeIncidentsCount: 3,
  unreadNotificationsCount: 5,
}
