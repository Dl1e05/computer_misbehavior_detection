import { createFileRoute, Outlet } from '@tanstack/react-router'
import { requireSession } from '@/app/access'
import { useSession } from '@/app/session'
import { AppShell } from '@/layouts/app-shell/app-shell'
import { LoadingState } from '@/shared/ui/loading-state'

function AppLayout() {
  const session = useSession()

  // The guard sends the user to /login right after the session ends
  if (!session) {
    return (
      <div className="p-8">
        <LoadingState label="Сессия завершена. Выполняется переход ко входу." />
      </div>
    )
  }

  return (
    <AppShell session={session}>
      <Outlet />
    </AppShell>
  )
}

export const Route = createFileRoute('/_app')({
  beforeLoad: requireSession,
  component: AppLayout,
})
