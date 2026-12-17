import type { ReactNode } from 'react'
import type { Session } from '@/app/session'
import { AlertToasts } from './alert-toasts'
import { Sidebar } from './sidebar'
import { TopBar } from './top-bar'

export function AppShell({ session, children }: { session: Session; children: ReactNode }) {
  return (
    <div className="flex min-h-screen flex-wrap bg-bg font-sans text-ink">
      <Sidebar session={session} />
      <div className="flex min-w-0 flex-[999_1_560px] flex-col">
        <TopBar />
        <main className="flex max-w-[1360px] flex-col gap-6 p-8">{children}</main>
      </div>
      <AlertToasts user={session.user} />
    </div>
  )
}
