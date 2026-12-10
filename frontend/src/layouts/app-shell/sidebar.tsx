import { Link, useNavigate } from '@tanstack/react-router'
import { canOpen } from '@/app/access'
import { clearSession, type Session } from '@/app/session'
import { useActiveIncidentsBadge } from '@/entities/incident/use-active-incidents-badge'
import { ROLE_LABEL } from '@/entities/user/model'
import { can } from '@/entities/user/permissions'
import { apiClient } from '@/shared/api/client'
import { LogoutIcon } from '@/shared/ui/icons/icons'
import { Logo } from '@/shared/ui/logo'
import { VisuallyHidden } from '@/shared/ui/visually-hidden'
import { ADMIN_NAV, MAIN_NAV, type NavItem } from './nav-items'

const NAV_ROW_CLASS =
  'flex min-h-10 items-center gap-3 border border-transparent px-3 text-[14px] text-nav hover:text-ink aria-[current=page]:border-accent-line aria-[current=page]:bg-accent-tint aria-[current=page]:font-medium aria-[current=page]:text-ink'

function NavRow({ item, counter }: { item: NavItem; counter?: string }) {
  const Icon = item.icon

  return (
    <Link to={item.to} activeOptions={{ exact: item.to === '/' }} className={NAV_ROW_CLASS}>
      <Icon className="flex-none" />
      <span>{item.label}</span>
      {counter ? (
        <span className="ml-auto inline-flex h-5 min-w-5 items-center justify-center border border-accent-line bg-accent-tint px-1.5 text-[12px] font-semibold text-accent-soft tabular-nums">
          <VisuallyHidden>, активных: </VisuallyHidden>
          {counter}
        </span>
      ) : null}
    </Link>
  )
}

function initialsOf(login: string): string {
  const initials = login
    .split(/[._-]+/)
    .filter(Boolean)
    .slice(0, 2)
    .map((part) => part[0]?.toLocaleUpperCase())
    .join('')
  return initials || login.slice(0, 2).toLocaleUpperCase()
}

export function Sidebar({ session }: { session: Session }) {
  const { user } = session
  const navigate = useNavigate()
  const activeIncidents = useActiveIncidentsBadge(can(user, 'incidents.view'))
  const mainItems = MAIN_NAV.filter((item) => canOpen(user, item.to))
  const adminItems = ADMIN_NAV.filter((item) => canOpen(user, item.to))

  const logout = () => {
    void apiClient
      .POST('/api/v1/auth/logout', {
        headers: { Authorization: `Bearer ${session.token}` },
      })
      .catch(() => undefined)
    clearSession()
    void navigate({ to: '/login', search: { returnTo: undefined }, replace: true })
  }

  return (
    <aside className="flex flex-[1_1_240px] flex-col gap-6 border-r border-line bg-panel px-4 py-5">
      <Link
        to="/"
        aria-label="Crimetor, кампус, на главную"
        className="flex items-center gap-[11px] px-[13px] pt-1 text-ink"
      >
        <Logo />
      </Link>

      <nav aria-label="Основное меню" className="flex flex-col gap-0.5">
        {mainItems.map((item) => (
          <NavRow
            key={item.to}
            item={item}
            counter={item.to === '/incidents' ? activeIncidents : undefined}
          />
        ))}

        {adminItems.length > 0 ? (
          <>
            <p className="mt-4 mb-1.5 px-[13px] text-[11px] tracking-[.14em] text-secondary">
              АДМИНИСТРИРОВАНИЕ
            </p>

            {adminItems.map((item) => (
              <NavRow key={item.to} item={item} />
            ))}
          </>
        ) : null}
      </nav>

      <div className="mt-auto flex flex-col gap-3">
        <div className="flex items-center gap-3 px-1">
          <span
            aria-hidden="true"
            className="flex size-9 flex-none items-center justify-center border border-field bg-card text-[12px] font-semibold tracking-[.04em] text-ink"
          >
            {initialsOf(user.login)}
          </span>
          <span className="flex min-w-0 flex-col gap-0.5">
            <span className="text-[14px] leading-[1.3] font-semibold">{user.login}</span>
            <span className="text-[12px] leading-[1.3] text-secondary">
              {ROLE_LABEL[user.role]}
            </span>
          </span>
        </div>
        <button
          type="button"
          onClick={logout}
          className="flex min-h-10 cursor-pointer items-center gap-2.5 px-3 text-[14px] text-nav hover:text-ink"
        >
          <LogoutIcon className="flex-none" />
          <span>Выйти</span>
        </button>
      </div>
    </aside>
  )
}
