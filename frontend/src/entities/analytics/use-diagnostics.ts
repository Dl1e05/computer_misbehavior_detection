import { useQuery } from '@tanstack/react-query'
import type { components } from '@/shared/api/schema.gen'
import { apiClient } from '@/shared/api/client'
import { ApiResponseError, retryServerErrors } from '@/shared/api/request-error'

export type Diagnostics = components['schemas']['DiagnosticsOut']

export function useDiagnostics(enabled = true) {
  return useQuery({
    queryKey: ['analytics', 'diagnostics'],
    enabled,
    refetchInterval: 30_000,
    retry: retryServerErrors,
    queryFn: async ({ signal }): Promise<Diagnostics> => {
      const result = await apiClient.GET('/api/v1/diagnostics', { signal })
      if (!result.response.ok || result.data === undefined) {
        throw new ApiResponseError(result.response.status, result.error)
      }
      return result.data
    },
  })
}
