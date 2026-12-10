import { useQuery } from '@tanstack/react-query'
import type { components } from '@/shared/api/schema.gen'
import { apiClient } from '@/shared/api/client'
import { ApiResponseError, retryServerErrors } from '@/shared/api/request-error'

export type CameraListItem = components['schemas']['CameraOut']

const CAMERAS_STALE_TIME_MS = 60_000

export function useCameras(enabled: boolean) {
  return useQuery({
    queryKey: ['cameras', 'list'],
    enabled,
    staleTime: CAMERAS_STALE_TIME_MS,
    retry: retryServerErrors,
    queryFn: async ({ signal }): Promise<CameraListItem[]> => {
      const result = await apiClient.GET('/api/v1/cameras', { signal })
      if (!result.response.ok || result.data === undefined) {
        throw new ApiResponseError(result.response.status, result.error)
      }
      return result.data.items
    },
  })
}
