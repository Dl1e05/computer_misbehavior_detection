import type { ComponentType } from 'react'
import type { IncidentType } from '@/entities/incident/model'
import type { IconProps } from './icons/icon-base'
import { FallIcon, FightIcon, FireIcon, ObjectTakenIcon, ZoneIntrusionIcon } from './icons/icons'

const ICON_BY_TYPE = {
  zone_intrusion: ZoneIntrusionIcon,
  fall: FallIcon,
  fight: FightIcon,
  fire: FireIcon,
  object_taken: ObjectTakenIcon,
} as const satisfies Record<IncidentType, ComponentType<IconProps>>

export function IncidentTypeIcon({ type, ...props }: IconProps & { type: IncidentType }) {
  const Icon = ICON_BY_TYPE[type]
  return <Icon {...props} />
}
