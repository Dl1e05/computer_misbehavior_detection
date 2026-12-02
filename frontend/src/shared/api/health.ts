import { useQuery } from '@tanstack/react-query'
import { apiClient } from './client'

export type BackendStatus = 'checking' | 'online' | 'offline'

const POLL_INTERVAL_MS = 15_000

export function useBackendStatus(): BackendStatus {
  const { isSuccess, isError } = useQuery({
    queryKey: ['health', 'live'],
    queryFn: async ({ signal }) => {
      const { data } = await apiClient.GET('/api/v1/health/live', { signal })
      if (data?.status !== 'ok') throw new Error('Backend is not live')
      return data
    },
    refetchInterval: POLL_INTERVAL_MS,
    retry: false,
    // Without it the query pauses while navigator.onLine is false and never reports "offline"
    networkMode: 'always',
  })

  if (isSuccess) return 'online'
  if (isError) return 'offline'
  return 'checking'
}
