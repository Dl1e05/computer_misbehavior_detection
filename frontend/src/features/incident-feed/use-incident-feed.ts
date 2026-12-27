import { useState } from 'react'
import { useInfiniteQuery, useQueryClient } from '@tanstack/react-query'
import type { components } from '@/shared/api/schema.gen'
import { useSession } from '@/app/session'
import { defaultStatuses, type FeedFilters } from '@/entities/incident/feed-filters'
import { apiClient } from '@/shared/api/client'
import { ApiResponseError, retryServerErrors } from '@/shared/api/request-error'

type FeedPage = components['schemas']['FeedPage']

async function fetchIncidentPage(
  filters: FeedFilters,
  cursor: string | undefined,
  signal: AbortSignal,
): Promise<FeedPage> {
  const result = await apiClient.GET('/api/v1/incidents', {
    params: { query: { ...filters, sort: filters.sort ?? 'severity', cursor } },
    signal,
  })
  if (!result.response.ok || result.data === undefined) {
    throw new ApiResponseError(result.response.status, result.error)
  }
  return result.data
}

function isInvalidCursorError(error: unknown): boolean {
  return (
    error instanceof ApiResponseError &&
    error.status === 400 &&
    error.fields.includes('query.cursor')
  )
}

// The filters are part of the key: a change starts a new feed from the first page. The root
// stays ['incidents'], so invalidating all incidents also refreshes the feed
export function useIncidentFeed(chosen: FeedFilters, enabled: boolean) {
  const session = useSession()
  const filters = { ...chosen, status: chosen.status ?? defaultStatuses(session?.user) }
  const queryClient = useQueryClient()
  const queryKey = ['incidents', 'feed', filters]
  const filtersKey = JSON.stringify(filters)
  const [restartedFor, setRestartedFor] = useState<string>()

  const query = useInfiniteQuery({
    queryKey,
    enabled,
    retry: retryServerErrors,
    initialPageParam: undefined as string | undefined,
    queryFn: ({ pageParam, signal }) => fetchIncidentPage(filters, pageParam, signal),
    getNextPageParam: (page) => page.next_cursor ?? undefined,
  })

  const loadMore = async () => {
    setRestartedFor(undefined)
    const result = await query.fetchNextPage()
    // A cursor the server no longer accepts cannot be retried: only the first page has none
    if (isInvalidCursorError(result.error)) {
      setRestartedFor(filtersKey)
      await queryClient.resetQueries({ queryKey, exact: true })
    }
  }

  return {
    query,
    items: query.data?.pages.flatMap((page) => page.items) ?? [],
    loadMore,
    restarted: restartedFor === filtersKey,
  }
}
