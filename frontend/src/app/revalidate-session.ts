import { apiClient } from '@/shared/api/client'
import { getSession, refreshSessionUser } from './session'

// A 401 clears the session in the auth middleware, other failures keep the restored one
export async function revalidateSession(): Promise<void> {
  const session = getSession()
  if (!session) return

  try {
    const { data } = await apiClient.GET('/api/v1/auth/me')
    if (data) refreshSessionUser(session.token, data)
  } catch {
    // Backend unreachable: the next request reports it, the offline indicator already shows it
  }
}
