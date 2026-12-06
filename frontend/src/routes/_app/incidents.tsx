import { useEffect } from 'react'
import { createFileRoute, Outlet, redirect, useLocation, useNavigate } from '@tanstack/react-router'
import { hasActiveSession, useSession } from '@/app/session'
import { LoadingState } from '@/shared/ui/loading-state'

function IncidentsLayout() {
  const session = useSession()
  const location = useLocation()
  const navigate = useNavigate()

  useEffect(() => {
    if (!session) {
      void navigate({
        to: '/login',
        search: { returnTo: location.pathname },
        replace: true,
      })
    }
  }, [location.pathname, navigate, session])

  if (!session) return <LoadingState label="Сессия завершена. Выполняется переход ко входу." />
  return <Outlet />
}

export const Route = createFileRoute('/_app/incidents')({
  beforeLoad: ({ location }) => {
    if (!hasActiveSession()) {
      throw redirect({
        to: '/login',
        search: { returnTo: location.pathname },
        replace: true,
      })
    }
  },
  component: IncidentsLayout,
})
