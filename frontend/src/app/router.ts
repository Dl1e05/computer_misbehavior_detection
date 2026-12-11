import { createRouter } from '@tanstack/react-router'
import type { FeedFilters } from '@/entities/incident/feed-filters'
import { NotFoundPage } from '@/shared/ui/not-found-page'
import { routeTree } from '@/routeTree.gen'
import { queryClient } from './query-client'
import { subscribeSession } from './session'

export const router = createRouter({
  routeTree,
  // Vite's base without the trailing slash: the app lives under /app/
  basepath: import.meta.env.BASE_URL.replace(/\/$/, ''),
  context: { queryClient },
  defaultPreload: 'intent',
  defaultNotFoundComponent: NotFoundPage,
})

// Guards run in beforeLoad: a login, logout, expiry or role change re-runs them for the current page
subscribeSession(() => void router.invalidate())

declare module '@tanstack/history' {
  interface HistoryState {
    // The journal filters a card was opened from, so its "back" link can restore them
    feedFilters?: FeedFilters
  }
}

declare module '@tanstack/react-router' {
  interface Register {
    router: typeof router
  }

  interface StaticDataRouteOption {
    title?: string
  }
}
