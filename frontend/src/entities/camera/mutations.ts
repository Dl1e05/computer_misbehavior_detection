import { useMutation, useQueryClient } from '@tanstack/react-query'
import type { components } from '@/shared/api/schema.gen'
import { apiClient } from '@/shared/api/client'
import { ApiResponseError } from '@/shared/api/request-error'
import { cameraKeys } from './use-cameras'

type CameraCreate = components['schemas']['CameraCreate']
type CameraUpdate = components['schemas']['CameraUpdate']
type ZoneCreate = components['schemas']['ZoneCreate']
type ZoneUpdate = components['schemas']['ZoneUpdate']
type CameraOut = components['schemas']['CameraOut']
type ZoneOut = components['schemas']['ZoneOut']

function invalidateCameras(queryClient: ReturnType<typeof useQueryClient>) {
  void queryClient.invalidateQueries({ queryKey: cameraKeys.all })
}

export function useCreateCamera() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: async (body: CameraCreate): Promise<CameraOut> => {
      const result = await apiClient.POST('/api/v1/cameras', { body })
      if (!result.response.ok || result.data === undefined) {
        throw new ApiResponseError(result.response.status, result.error)
      }
      return result.data
    },
    onSuccess: () => invalidateCameras(queryClient),
  })
}

export function useUpdateCamera() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: async ({ cameraId, body }: { cameraId: string; body: CameraUpdate }) => {
      const result = await apiClient.PATCH('/api/v1/cameras/{camera_id}', {
        params: { path: { camera_id: cameraId } },
        body,
      })
      if (!result.response.ok || result.data === undefined) {
        throw new ApiResponseError(result.response.status, result.error)
      }
      return result.data
    },
    onSuccess: () => invalidateCameras(queryClient),
  })
}

export function useCreateZone(cameraId: string) {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: async (body: ZoneCreate): Promise<ZoneOut> => {
      const result = await apiClient.POST('/api/v1/cameras/{camera_id}/zones', {
        params: { path: { camera_id: cameraId } },
        body,
      })
      if (!result.response.ok || result.data === undefined) {
        throw new ApiResponseError(result.response.status, result.error)
      }
      return result.data
    },
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: cameraKeys.zones(cameraId) })
    },
  })
}

export function useUpdateZone(cameraId: string) {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: async ({ zoneId, body }: { zoneId: string; body: ZoneUpdate }) => {
      const result = await apiClient.PATCH('/api/v1/zones/{zone_id}', {
        params: { path: { zone_id: zoneId } },
        body,
      })
      if (!result.response.ok || result.data === undefined) {
        throw new ApiResponseError(result.response.status, result.error)
      }
      return result.data
    },
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: cameraKeys.zones(cameraId) })
    },
  })
}
