import { apiClient } from '@/shared/api/client'
import { getSession, refreshSessionUser } from './session'

const REVALIDATION_TIMEOUT_MS = 2500
let revalidationRequired = false
let revalidationPending = false

// A 401 clears the session in the auth middleware, other failures keep the restored one
export async function revalidateSession(timeoutMs = REVALIDATION_TIMEOUT_MS): Promise<void> {
  const session = getSession()
  if (!session) {
    revalidationRequired = false
    return
  }

  const controller = new AbortController()
  const timeout = setTimeout(() => controller.abort(), timeoutMs)
  revalidationPending = true
  try {
    const result = await apiClient.GET('/api/v1/auth/me', { signal: controller.signal })
    if (result.response.ok && result.data) {
      refreshSessionUser(session.token, result.data)
      revalidationRequired = false
    } else {
      revalidationRequired = result.response.status !== 401 && getSession()?.token === session.token
    }
  } catch {
    // Backend unreachable: the next request reports it, the offline indicator already shows it
    revalidationRequired = getSession()?.token === session.token
  } finally {
    clearTimeout(timeout)
    revalidationPending = false
  }
}

export function revalidateSessionIfNeeded(): void {
  if (revalidationRequired && !revalidationPending) void revalidateSession()
}
