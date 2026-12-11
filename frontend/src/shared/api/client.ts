import createClient from 'openapi-fetch'
import type { Middleware } from 'openapi-fetch'
import { clearSession, getSession } from '@/app/session'
import type { paths } from './schema.gen'

export const apiClient = createClient<paths>({ baseUrl: '' })

// Login has no session yet, health endpoints are anonymous probes
function isPublicPath(schemaPath: string): boolean {
  return schemaPath === '/api/v1/auth/login' || schemaPath.startsWith('/api/v1/health/')
}

const authMiddleware: Middleware = {
  onRequest({ request, schemaPath }) {
    if (isPublicPath(schemaPath)) return

    const headers = new Headers(request.headers)
    const session = getSession()
    if (session && Date.parse(session.expiresAt) <= Date.now()) {
      clearSession()
    } else if (session) {
      headers.set('Authorization', `Bearer ${session.token}`)
    }

    return new Request(request, { headers, cache: 'no-store' })
  },
  onResponse({ request, response }) {
    const session = getSession()
    if (
      response.status === 401 &&
      session &&
      request.headers.get('Authorization') === `Bearer ${session.token}`
    ) {
      clearSession()
    }
  },
}

apiClient.use(authMiddleware)
