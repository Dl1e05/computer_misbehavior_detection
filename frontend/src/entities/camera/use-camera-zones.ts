import { useQuery } from '@tanstack/react-query'
import type { components } from '@/shared/api/schema.gen'
import { apiClient } from '@/shared/api/client'
import { ApiResponseError, retryServerErrors } from '@/shared/api/request-error'
import { cameraKeys } from './use-cameras'

export type CameraZone = components['schemas']['ZoneOut']

export function useCameraZones(cameraId: string, enabled: boolean) {
  return useQuery({
    queryKey: cameraKeys.zones(cameraId),
    enabled,
    staleTime: 60_000,
    retry: retryServerErrors,
    queryFn: async ({ signal }): Promise<CameraZone[]> => {
      const result = await apiClient.GET('/api/v1/cameras/{camera_id}/zones', {
        params: { path: { camera_id: cameraId } },
        signal,
      })
      if (!result.response.ok || result.data === undefined) {
        throw new ApiResponseError(result.response.status, result.error)
      }
      return result.data.items
    },
  })
}
