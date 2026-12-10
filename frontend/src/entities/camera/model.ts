import type { components } from '@/shared/api/schema.gen'

export type Camera = components['schemas']['CameraOut']
export type CameraStatus = components['schemas']['CameraStatus']
export type CameraStatusOut = components['schemas']['CameraStatusOut']
export type CameraSourceType = components['schemas']['CameraSourceType']
export type Zone = components['schemas']['ZoneOut']

export const CAMERA_STATUSES = [
  'online',
  'offline',
  'error',
] as const satisfies readonly CameraStatus[]
export const CAMERA_SOURCE_TYPES = ['rtsp', 'file'] as const satisfies readonly CameraSourceType[]
