import type { Camera } from './model'

// Temporary data until the cameras API exists; cam-01 matches the dev MediaMTX test stream (frontend/dev)
export const CAMERAS_PLACEHOLDER: readonly Camera[] = [
  {
    id: '00000000-0000-4000-8000-000000000001',
    code: 'cam-01',
    name: 'Ауд. 214, вид от доски',
    sourceType: 'rtsp',
    status: 'online',
    enabled: true,
    lastSeenAt: null,
    building: 'Корпус А',
    room: 'Ауд. 214, 2 этаж',
  },
  {
    id: '00000000-0000-4000-8000-000000000002',
    code: 'cam-02',
    name: 'Коридор, лестница',
    sourceType: 'rtsp',
    status: 'online',
    enabled: true,
    lastSeenAt: null,
    building: 'Корпус А',
    room: 'Коридор, 2 этаж',
  },
  {
    id: '00000000-0000-4000-8000-000000000003',
    code: 'cam-03',
    name: 'Ауд. 118, вид от входа',
    sourceType: 'rtsp',
    status: 'offline',
    enabled: false,
    lastSeenAt: null,
    building: 'Корпус Б',
    room: 'Ауд. 118, 1 этаж',
  },
  {
    id: '00000000-0000-4000-8000-000000000004',
    code: 'cam-04',
    name: 'Спортзал, вид с потолка',
    sourceType: 'file',
    status: 'offline',
    enabled: true,
    lastSeenAt: null,
    building: 'Корпус Б',
    room: 'Спортзал, 1 этаж',
  },
]

export function fetchCameraPlaceholder(code: string): Promise<Camera | null> {
  return Promise.resolve(CAMERAS_PLACEHOLDER.find((camera) => camera.code === code) ?? null)
}
