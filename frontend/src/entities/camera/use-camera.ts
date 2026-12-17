import { useCameras } from './use-cameras'

export function useCamera(code: string) {
  const cameras = useCameras(true)
  return { ...cameras, data: cameras.data?.find((camera) => camera.code === code) }
}
