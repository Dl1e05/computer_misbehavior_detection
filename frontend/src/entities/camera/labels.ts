import type { CameraSourceType, CameraStatus } from './model'

export const CAMERA_STATUS_LABEL = {
  online: 'В сети',
  offline: 'Не в сети',
  error: 'Ошибка',
} as const satisfies Record<CameraStatus, string>

export const CAMERA_SOURCE_TYPE_LABEL = {
  rtsp: 'RTSP-поток',
  file: 'Видеофайл',
} as const satisfies Record<CameraSourceType, string>
