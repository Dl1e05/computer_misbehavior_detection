import { createFileRoute } from '@tanstack/react-router'
import { LoginPage } from '@/features/login/login-page'

const INCIDENT_RETURN_PATH = /^\/incidents\/([0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12})\/?$/i

function validateSearch(search: Record<string, unknown>) {
  const value = search.returnTo
  if (typeof value !== 'string') return { returnTo: undefined }

  const match = value.match(INCIDENT_RETURN_PATH)
  return { returnTo: match ? `/incidents/${match[1]}` : undefined }
}

function LoginRoute() {
  const { returnTo } = Route.useSearch()
  const incidentId = returnTo?.slice('/incidents/'.length)
  return <LoginPage incidentId={incidentId} />
}

export const Route = createFileRoute('/login')({
  staticData: { title: 'Вход' },
  validateSearch,
  component: LoginRoute,
})
