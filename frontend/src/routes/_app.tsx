import { createFileRoute, Outlet } from '@tanstack/react-router'
import { AppShell } from '@/layouts/app-shell/app-shell'

function AppLayout() {
  return (
    <AppShell>
      <Outlet />
    </AppShell>
  )
}

export const Route = createFileRoute('/_app')({
  component: AppLayout,
})
