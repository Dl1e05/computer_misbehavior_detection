import type { ComponentType } from 'react'
import type { IconProps } from '@/shared/ui/icons/icon-base'
import {
  AlertTriangleIcon,
  BarChartIcon,
  CameraIcon,
  EscalationStepsIcon,
  GridIcon,
  MapIcon,
  PulseIcon,
  UsersIcon,
} from '@/shared/ui/icons/icons'

export interface NavItem {
  to:
    | '/'
    | '/cameras'
    | '/map'
    | '/incidents'
    | '/statistics'
    | '/admin/escalations'
    | '/admin/users'
    | '/system'
  label: string
  icon: ComponentType<IconProps>
}

export const MAIN_NAV: readonly NavItem[] = [
  { to: '/', label: 'Обзор', icon: GridIcon },
  { to: '/cameras', label: 'Камеры', icon: CameraIcon },
  { to: '/map', label: 'Карта кампуса', icon: MapIcon },
  { to: '/incidents', label: 'Инциденты', icon: AlertTriangleIcon },
  { to: '/statistics', label: 'Статистика', icon: BarChartIcon },
]

export const ADMIN_NAV: readonly NavItem[] = [
  { to: '/admin/escalations', label: 'Правила реагирования', icon: EscalationStepsIcon },
  { to: '/admin/users', label: 'Пользователи', icon: UsersIcon },
  { to: '/system', label: 'Состояние системы', icon: PulseIcon },
]
