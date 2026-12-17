import { useQuery } from '@tanstack/react-query'
import type { components } from '@/shared/api/schema.gen'
import { apiClient } from '@/shared/api/client'
import { ApiResponseError, retryServerErrors } from '@/shared/api/request-error'

export type Readiness = components['schemas']['ReadinessResponse']

export function useReadiness(enabled = true) {
  return useQuery({
    queryKey: ['health', 'ready'],
    enabled,
    refetchInterval: 30_000,
    retry: retryServerErrors,
    queryFn: async ({ signal }): Promise<Readiness> => {
      const result = await apiClient.GET('/api/v1/health/ready', { signal })
      if (result.response.status === 503) {
        if (result.error === undefined) {
          throw new ApiResponseError(result.response.status)
        }
        return result.error
      }
      if (!result.response.ok || result.data === undefined) {
        throw new ApiResponseError(result.response.status, result.error)
      }
      return result.data
    },
  })
}
