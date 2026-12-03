import type { CameraStatus } from './model'

export const CAMERA_STATUS_DOT = {
  online: 'bg-green',
  offline: 'bg-muted',
  error: 'bg-accent',
} as const satisfies Record<CameraStatus, string>
