import { createFileRoute, redirect } from '@tanstack/react-router'
import { homePath } from '@/app/access'
import { getActiveSession } from '@/app/session'
import { LoginPage } from '@/features/login/login-page'

// Only same-origin paths survive, so the login page cannot be used as an open redirect
function sameOriginPath(value: unknown): string | undefined {
  if (typeof value !== 'string') return undefined

  try {
    const url = new URL(value, window.location.origin)
    if (url.origin !== window.location.origin || url.pathname === '/login') return undefined
    return url.pathname + url.search + url.hash
  } catch {
    return undefined
  }
}

function validateSearch(search: Record<string, unknown>) {
  return { returnTo: sameOriginPath(search.returnTo) }
}

function LoginRoute() {
  const { returnTo } = Route.useSearch()
  return <LoginPage returnTo={returnTo} />
}

export const Route = createFileRoute('/login')({
  staticData: { title: 'Вход' },
  validateSearch,
  beforeLoad: ({ search }) => {
    const session = getActiveSession()
    if (!session) return
    if (search.returnTo) throw redirect({ href: search.returnTo, replace: true })
    throw redirect({ to: homePath(session.user), replace: true })
  },
  component: LoginRoute,
})
