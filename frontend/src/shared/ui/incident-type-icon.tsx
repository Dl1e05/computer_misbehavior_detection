import type { ComponentType } from 'react'
import type { IncidentType } from '@/entities/incident/model'
import type { IconProps } from './icons/icon-base'
import {
  AlertTriangleIcon,
  FallIcon,
  FightIcon,
  FireIcon,
  ObjectTakenIcon,
  ZoneIntrusionIcon,
} from './icons/icons'

const ICON_BY_TYPE = {
  zone_intrusion: ZoneIntrusionIcon,
  fall: FallIcon,
  fight: FightIcon,
  fire: FireIcon,
  object_taken: ObjectTakenIcon,
} as const satisfies Record<IncidentType, ComponentType<IconProps>>

// The backend is updated first: a type newer than this build gets the generic icon, not a crash.
// hasOwn, so a type named like an Object method (constructor, toString) is not taken for an icon.
export function IncidentTypeIcon({ type, ...props }: IconProps & { type: IncidentType }) {
  if (!Object.hasOwn(ICON_BY_TYPE, type)) return <AlertTriangleIcon {...props} />
  const Icon = ICON_BY_TYPE[type]
  return <Icon {...props} />
}
