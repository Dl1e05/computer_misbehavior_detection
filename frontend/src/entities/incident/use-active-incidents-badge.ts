import { useQuery } from '@tanstack/react-query'
import { apiClient } from '@/shared/api/client'
import { ApiResponseError } from '@/shared/api/request-error'

const FEED_LIMIT_MAX = 200
const REFRESH_INTERVAL_MS = 30_000

// There is no count endpoint, so the count comes from one page of the feed: a next cursor means "more"
export function useActiveIncidentsCount(enabled: boolean) {
  return useQuery({
    queryKey: ['incidents', 'active-count'],
    enabled,
    refetchInterval: REFRESH_INTERVAL_MS,
    queryFn: async ({ signal }) => {
      const result = await apiClient.GET('/api/v1/incidents', {
        params: { query: { status: ['NEW', 'IN_PROGRESS'], limit: FEED_LIMIT_MAX } },
        signal,
      })
      if (!result.response.ok || result.data === undefined) {
        throw new ApiResponseError(result.response.status)
      }
      return { count: result.data.items.length, hasMore: result.data.next_cursor !== null }
    },
  })
}

export function useActiveIncidentsBadge(enabled: boolean): string | undefined {
  const { data } = useActiveIncidentsCount(enabled)

  if (!data || data.count === 0) return undefined
  return data.hasMore ? `${data.count}+` : String(data.count)
}
