import { useQuery } from '@tanstack/react-query'
import { fetchCameraPlaceholder } from './cameras-placeholder'

export function useCamera(code: string) {
  return useQuery({
    queryKey: ['cameras', code],
    queryFn: () => fetchCameraPlaceholder(code),
  })
}
