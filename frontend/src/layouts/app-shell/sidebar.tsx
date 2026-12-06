import { Link, useNavigate } from '@tanstack/react-router'
import { SESSION_PLACEHOLDER } from '@/app/session-placeholder'
import { clearSession, useSession } from '@/app/session'
import { ROLE_LABEL } from '@/entities/user/model'
import { apiClient } from '@/shared/api/client'
import { LogoutIcon } from '@/shared/ui/icons/icons'
import { Logo } from '@/shared/ui/logo'
import { VisuallyHidden } from '@/shared/ui/visually-hidden'
import { ADMIN_NAV, MAIN_NAV, type NavItem } from './nav-items'

const NAV_ROW_CLASS =
  'flex min-h-10 items-center gap-3 border border-transparent px-3 text-[14px] text-nav hover:text-ink aria-[current=page]:border-accent-line aria-[current=page]:bg-accent-tint aria-[current=page]:font-medium aria-[current=page]:text-ink'

function NavRow({ item, counter = 0 }: { item: NavItem; counter?: number }) {
  const Icon = item.icon

  return (
    <Link to={item.to} activeOptions={{ exact: item.to === '/' }} className={NAV_ROW_CLASS}>
      <Icon className="flex-none" />
      <span>{item.label}</span>
      {counter > 0 ? (
        <span className="ml-auto inline-flex h-5 min-w-5 items-center justify-center border border-accent-line bg-accent-tint px-1.5 text-[12px] font-semibold text-accent-soft tabular-nums">
          <VisuallyHidden>, активных: </VisuallyHidden>
          {counter}
        </span>
      ) : null}
    </Link>
  )
}

export function Sidebar() {
  const session = useSession()
  const navigate = useNavigate()
  const fallback = SESSION_PLACEHOLDER.user
  const login = session?.user.login
  const initials = login
    ? login
        .split(/[._-]+/)
        .filter(Boolean)
        .slice(0, 2)
        .map((part) => part[0]?.toLocaleUpperCase())
        .join('') || login.slice(0, 2).toLocaleUpperCase()
    : fallback.initials
  const user = session
    ? {
        name: session.user.login,
        initials,
        role: session.user.role,
        shift: 'Сессия активна',
      }
    : fallback

  const logout = () => {
    if (session) {
      void apiClient
        .POST('/api/v1/auth/logout', {
          headers: { Authorization: `Bearer ${session.token}` },
        })
        .catch(() => undefined)
      clearSession()
    }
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
        {MAIN_NAV.map((item) => (
          <NavRow
            key={item.to}
            item={item}
            counter={
              item.to === '/incidents' && !session ? SESSION_PLACEHOLDER.activeIncidentsCount : 0
            }
          />
        ))}

        <p className="mt-4 mb-1.5 px-[13px] text-[11px] tracking-[.14em] text-secondary">
          АДМИНИСТРИРОВАНИЕ
        </p>

        {ADMIN_NAV.map((item) => (
          <NavRow key={item.to} item={item} />
        ))}
      </nav>

      <div className="mt-auto flex flex-col gap-3">
        <div className="flex items-center gap-3 px-1">
          <span
            aria-hidden="true"
            className="flex size-9 flex-none items-center justify-center border border-field bg-card text-[12px] font-semibold tracking-[.04em] text-ink"
          >
            {user.initials}
          </span>
          <span className="flex min-w-0 flex-col gap-0.5">
            <span className="text-[14px] leading-[1.3] font-semibold">{user.name}</span>
            <span className="text-[12px] leading-[1.3] text-secondary">
              {ROLE_LABEL[user.role]} / {user.shift}
            </span>
          </span>
        </div>
        {session ? (
          <button
            type="button"
            onClick={logout}
            className="flex min-h-10 cursor-pointer items-center gap-2.5 px-3 text-[14px] text-nav hover:text-ink"
          >
            <LogoutIcon className="flex-none" />
            <span>Выйти</span>
          </button>
        ) : (
          <Link
            to="/login"
            search={{ returnTo: undefined }}
            className="flex min-h-10 items-center gap-2.5 px-3 text-[14px] text-nav hover:text-ink"
          >
            <LogoutIcon className="flex-none" />
            <span>Войти</span>
          </Link>
        )}
      </div>
    </aside>
  )
}
