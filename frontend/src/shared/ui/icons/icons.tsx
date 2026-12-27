import { IconBase, type IconProps } from './icon-base'

export function GridIcon(props: IconProps) {
  return (
    <IconBase {...props}>
      <rect x="4" y="4" width="7" height="7" />
      <rect x="13" y="4" width="7" height="7" />
      <rect x="4" y="13" width="7" height="7" />
      <rect x="13" y="13" width="7" height="7" />
    </IconBase>
  )
}

export function CameraIcon(props: IconProps) {
  return (
    <IconBase {...props}>
      <rect x="3" y="7" width="13" height="10" />
      <path d="M16 10l5-3v10l-5-3" />
    </IconBase>
  )
}

export function MapIcon(props: IconProps) {
  return (
    <IconBase {...props}>
      <path d="M9 4 3 6v14l6-2 6 2 6-2V4l-6 2z" />
      <path d="M9 4v14M15 6v14" />
    </IconBase>
  )
}

export function AlertTriangleIcon(props: IconProps) {
  return (
    <IconBase {...props}>
      <path d="M12 4 21 20H3z" />
      <path d="M12 10v4M12 17v.5" />
    </IconBase>
  )
}

export function BarChartIcon(props: IconProps) {
  return (
    <IconBase {...props}>
      <path d="M5 20v-7M12 20V5M19 20V10" />
    </IconBase>
  )
}

export function EscalationStepsIcon(props: IconProps) {
  return (
    <IconBase {...props}>
      <path d="M3 19h5v-5h5V9h5V4h3" />
    </IconBase>
  )
}

export function UsersIcon(props: IconProps) {
  return (
    <IconBase {...props}>
      <circle cx="9" cy="8" r="3.5" />
      <path d="M2.5 20c0-3.6 2.9-6 6.5-6s6.5 2.4 6.5 6" />
      <path d="M16 4.6a3.5 3.5 0 0 1 0 6.8M18 14.3c2.3.7 3.5 2.7 3.5 5.7" />
    </IconBase>
  )
}

export function PulseIcon(props: IconProps) {
  return (
    <IconBase {...props}>
      <path d="M3 12h4l3-7 4 14 3-7h4" />
    </IconBase>
  )
}

export function LogoutIcon(props: IconProps) {
  return (
    <IconBase {...props}>
      <path d="M10 4H4v16h6" />
      <path d="M9 12h12M17 8l4 4-4 4" />
    </IconBase>
  )
}

export function BellIcon(props: IconProps) {
  return (
    <IconBase {...props}>
      <path d="M6 17v-6a6 6 0 0 1 12 0v6l2 2H4z" />
      <path d="M10 21h4" />
    </IconBase>
  )
}

export function SearchIcon(props: IconProps) {
  return (
    <IconBase {...props}>
      <circle cx="11" cy="11" r="6.5" />
      <path d="M16 16l5 5" />
    </IconBase>
  )
}

export function EyeIcon(props: IconProps) {
  return (
    <IconBase {...props}>
      <path d="M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7S2 12 2 12z" />
      <circle cx="12" cy="12" r="3" />
    </IconBase>
  )
}

export function EyeOffIcon(props: IconProps) {
  return (
    <IconBase {...props}>
      <path d="M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7S2 12 2 12z" />
      <circle cx="12" cy="12" r="3" />
      <path d="M4 4l16 16" />
    </IconBase>
  )
}

export function AlertCircleIcon(props: IconProps) {
  return (
    <IconBase {...props}>
      <circle cx="12" cy="12" r="9" />
      <path d="M12 7v6M12 16.5v.5" />
    </IconBase>
  )
}

export function CloseIcon(props: IconProps) {
  return (
    <IconBase {...props}>
      <path d="M6 6l12 12M18 6 6 18" />
    </IconBase>
  )
}

export function VolumeIcon(props: IconProps) {
  return (
    <IconBase {...props}>
      <path d="M4 9.5v5h4l5 4v-13l-5 4z" />
      <path d="M16.5 9a4 4 0 0 1 0 6M19 6.5a7.5 7.5 0 0 1 0 11" />
    </IconBase>
  )
}

export function VolumeOffIcon(props: IconProps) {
  return (
    <IconBase {...props}>
      <path d="M4 9.5v5h4l5 4v-13l-5 4z" />
      <path d="M17 9.5l4 5M21 9.5l-4 5" />
    </IconBase>
  )
}

export function ExpandIcon(props: IconProps) {
  return (
    <IconBase {...props}>
      <path d="M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5" />
    </IconBase>
  )
}

export function CollapseIcon(props: IconProps) {
  return (
    <IconBase {...props}>
      <path d="M9 4v5H4M20 9h-5V4M15 20v-5h5M4 15h5v5" />
    </IconBase>
  )
}

export function SnapshotIcon(props: IconProps) {
  return (
    <IconBase {...props}>
      <path d="M4 8h3l2-3h6l2 3h3v11H4z" />
      <circle cx="12" cy="13" r="3.2" />
    </IconBase>
  )
}

export function PlayIcon(props: IconProps) {
  return (
    <IconBase {...props}>
      <path d="M8 5v14l11-7z" />
    </IconBase>
  )
}

export function FightIcon(props: IconProps) {
  return (
    <IconBase {...props}>
      <path d="M5 5.5a2 2 0 1 0 4 0 2 2 0 1 0-4 0M15 5.5a2 2 0 1 0 4 0 2 2 0 1 0-4 0M7 8.5V14M17 8.5V14M7 14l-3 6M7 14l3 6M17 14l-3 6M17 14l3 6M7 10.5l5 2M17 10.5l-5 2" />
    </IconBase>
  )
}

export function FireIcon(props: IconProps) {
  return (
    <IconBase {...props}>
      <path d="M12 3c1 3.6 5.2 5.6 5.2 10a5.2 5.2 0 0 1-10.4 0c0-2.2 1-3.4 2.2-4.4.1 1.5.7 2.2 1.4 2.5C10.2 8.6 10.9 5.8 12 3z" />
    </IconBase>
  )
}

export function ObjectTakenIcon(props: IconProps) {
  return (
    <IconBase {...props}>
      <path d="M4 11h11v9H4zM7 11V9a2.5 2.5 0 0 1 5 0v2" />
      <path d="M14 5h6v6M20 5l-5 5" />
    </IconBase>
  )
}

export function ZoneIntrusionIcon(props: IconProps) {
  return (
    <IconBase {...props}>
      <path d="M4 7V4h3M10.5 4h3M17 4h3v3M20 10.5v3M20 17v3h-3M13.5 20h-3M7 20H4v-3M4 13.5v-3M10.2 10a1.8 1.8 0 1 0 3.6 0 1.8 1.8 0 1 0-3.6 0M8.5 16.5c0-2 1.5-3.2 3.5-3.2s3.5 1.2 3.5 3.2" />
    </IconBase>
  )
}

export function FallIcon(props: IconProps) {
  return (
    <IconBase {...props}>
      <path d="M15 5.2a1.8 1.8 0 1 0 3.6 0 1.8 1.8 0 1 0-3.6 0M14.5 9 10 14.5M10 14.5l-4.5 2M10 14.5l3.5 5M13 10.8 8.5 8.8M3 21.5h18" />
    </IconBase>
  )
}

export function PersonFrameIcon(props: IconProps) {
  return (
    <IconBase {...props}>
      <path d="M4 8V4h4M16 4h4v4M20 16v4h-4M8 20H4v-4" />
      <circle cx="12" cy="10" r="2.5" />
      <path d="M7.5 17c.6-2.4 2.3-3.6 4.5-3.6s3.9 1.2 4.5 3.6" />
    </IconBase>
  )
}
