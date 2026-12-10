import { createRouter } from '@tanstack/react-router'
import { NotFoundPage } from '@/shared/ui/not-found-page'
import { routeTree } from '@/routeTree.gen'
import { queryClient } from './query-client'
import { subscribeSession } from './session'

export const router = createRouter({
  routeTree,
  context: { queryClient },
  defaultPreload: 'intent',
  defaultNotFoundComponent: NotFoundPage,
})

// Guards run in beforeLoad: a login, logout, expiry or role change re-runs them for the current page
subscribeSession(() => void router.invalidate())

declare module '@tanstack/react-router' {
  interface Register {
    router: typeof router
  }

  interface StaticDataRouteOption {
    title?: string
  }
}
