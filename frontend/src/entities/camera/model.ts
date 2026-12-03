export const CAMERA_STATUSES = ['online', 'offline', 'error'] as const
export type CameraStatus = (typeof CAMERA_STATUSES)[number]

export const CAMERA_SOURCE_TYPES = ['rtsp', 'file'] as const
export type CameraSourceType = (typeof CAMERA_SOURCE_TYPES)[number]

export interface Camera {
  id: string
  code: string
  name: string
  sourceType: CameraSourceType
  status: CameraStatus
  enabled: boolean
  lastSeenAt: string | null
  // Not in the backend model yet, shown by the camera page mockup
  building: string
  room: string
}
