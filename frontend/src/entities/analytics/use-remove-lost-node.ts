import { useMutation, useQueryClient } from '@tanstack/react-query'
import { apiClient } from '@/shared/api/client'
import { ApiResponseError } from '@/shared/api/request-error'

export function useRemoveLostNode() {
  const queryClient = useQueryClient()

  return useMutation({
    mutationFn: async (nodeId: string): Promise<void> => {
      const result = await apiClient.DELETE('/api/v1/analytics/nodes/{node_id}', {
        params: { path: { node_id: nodeId } },
      })
      if (!result.response.ok) {
        throw new ApiResponseError(result.response.status, result.error)
      }
    },
    onSuccess: async () => {
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: ['analytics'] }),
        queryClient.invalidateQueries({ queryKey: ['health'] }),
      ])
    },
  })
}
