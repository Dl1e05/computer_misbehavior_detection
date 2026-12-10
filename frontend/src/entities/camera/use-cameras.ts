import { useQuery } from '@tanstack/react-query'
import type { components } from '@/shared/api/schema.gen'
import { apiClient } from '@/shared/api/client'
import { ApiResponseError, retryServerErrors } from '@/shared/api/request-error'

export type CameraListItem = components['schemas']['CameraOut']
export type CameraStatus = components['schemas']['CameraStatusOut']

const CAMERAS_STALE_TIME_MS = 60_000

export const cameraKeys = {
  all: ['cameras'] as const,
  list: ['cameras', 'list'] as const,
  status: (cameraId: string) => ['cameras', 'status', cameraId] as const,
  zones: (cameraId: string) => ['cameras', 'zones', cameraId] as const,
}

export function useCameras(enabled: boolean) {
  return useQuery({
    queryKey: cameraKeys.list,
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

export function useCameraStatus(cameraId: string | undefined, enabled = true) {
  return useQuery({
    queryKey: cameraId ? cameraKeys.status(cameraId) : [...cameraKeys.all, 'status', null],
    enabled: enabled && cameraId !== undefined,
    staleTime: 10_000,
    refetchInterval: enabled && cameraId !== undefined ? 15_000 : false,
    retry: retryServerErrors,
    queryFn: async ({ signal }): Promise<CameraStatus> => {
      if (cameraId === undefined) throw new Error('Camera id is required')
      const result = await apiClient.GET('/api/v1/cameras/{camera_id}/status', {
        params: { path: { camera_id: cameraId } },
        signal,
      })
      if (!result.response.ok || result.data === undefined) {
        throw new ApiResponseError(result.response.status, result.error)
      }
      return result.data
    },
  })
}
