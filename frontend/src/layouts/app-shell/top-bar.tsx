import { Link } from '@tanstack/react-router'
import { SESSION_PLACEHOLDER } from '@/app/session-placeholder'
import { BellIcon, SearchIcon } from '@/shared/ui/icons/icons'
import { LiveIndicator } from './live-indicator'

export function TopBar() {
  const { unreadNotificationsCount } = SESSION_PLACEHOLDER
  const bellLabel =
    unreadNotificationsCount > 0 ? `Уведомления, ${unreadNotificationsCount} новых` : 'Уведомления'

  return (
    <header className="flex min-h-16 flex-wrap items-center gap-4 border-b border-line px-8 py-2.5">
      <div className="relative max-w-[360px] flex-[1_1_280px]">
        <label htmlFor="shell-search" className="sr-only">
          Поиск по инцидентам, камерам, аудиториям
        </label>
        <SearchIcon className="pointer-events-none absolute top-[11px] left-3 text-secondary" />
        <input
          id="shell-search"
          type="search"
          placeholder="Поиск по инцидентам, камерам, аудиториям"
          className="min-h-10 w-full border border-field bg-bg pr-3 pl-10 text-[14px] text-ink"
        />
      </div>

      <div className="min-w-0 flex-[1_1_0]" />

      <LiveIndicator />

      <Link
        to="/notifications"
        aria-label={bellLabel}
        className="relative flex size-10 flex-none items-center justify-center border border-field text-ink aria-[current=page]:border-accent-line aria-[current=page]:bg-accent-tint"
      >
        <BellIcon />
        {unreadNotificationsCount > 0 ? (
          <span
            aria-hidden="true"
            className="absolute -top-1.5 -right-1.5 h-4 min-w-4 rounded-pill bg-accent px-1 text-center text-[11px] leading-4 font-bold text-bg tabular-nums"
          >
            {unreadNotificationsCount}
          </span>
        ) : null}
      </Link>
    </header>
  )
}
